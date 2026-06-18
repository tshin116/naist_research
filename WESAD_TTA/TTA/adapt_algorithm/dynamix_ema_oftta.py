"""DynaMix EMA-OFTTA for WESAD 1D-CNN.

This method combines DynaMix EMA-Tent style BatchNorm statistics with the
OFTTA/T3A classifier-side support adjustment.
"""

from copy import deepcopy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from TTA.adapt_algorithm.common import (
    class_logits_to_model_logits,
    classifier_weights,
    forward_with_features,
    logits_to_class_logits,
    set_dropout_eval,
    softmax_entropy,
)
from TTA.adapt_algorithm.mi_dynamic_ema_tent import (
    MIDynamicEMABatchNorm1d,
    estimate_batch_gate,
    prediction_distribution,
)


class DynaMixEMAOFTTA(nn.Module):
    """Dynamic EMA BatchNorm statistics plus OFTTA classifier adjustment."""

    def __init__(self, model, optimizer=None, steps=1, episodic=False, label_mode="binary", args=None):
        super().__init__()
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        self.episodic = episodic
        self.label_mode = label_mode
        self.args = args
        if steps <= 0:
            raise ValueError("dynamix_ema_oftta requires at least one adaptation step")

        self.disable_dropout = getattr(args, "disable_dropout", False)
        self.mi_gate = getattr(args, "mi_gate", False)
        self.dynamic_mixture_weights = getattr(args, "dynamic_mixture_weights", True)
        self.gate_aware_ema = getattr(args, "gate_aware_ema", False)
        self.entropy_update = bool(getattr(args, "entropy_update", True))
        self.loss_gate = getattr(args, "mi_loss_gate", True)
        self.gate_threshold = float(getattr(args, "gate_threshold", 0.2))
        self.mi_gate_power = float(getattr(args, "mi_gate_power", 1.0))
        self.mi_min_gate = float(getattr(args, "mi_min_gate", 0.0))
        self.probe_batch_weight = float(getattr(args, "mi_probe_batch_weight", 0.0))
        self.w_batch_max = float(getattr(args, "w_batch_max", getattr(args, "ema_tent_batch_weight", 0.3)))
        self.rho_k = float(getattr(args, "rho_k", 128.0))
        self.ema_momentum = float(getattr(args, "ema_momentum", getattr(args, "ema_tent_momentum", 0.8)))
        self.eps = float(getattr(args, "mi_gate_eps", 1e-12))
        self.filter_K = int(getattr(args, "filter_K", 25))
        self.num_classes = int(getattr(args, "num_classes", 2))

        self.bn_layers = [module for module in model.modules() if isinstance(module, MIDynamicEMABatchNorm1d)]
        self.diagnostics = []
        self._batch_index = 0
        self.n_eff = 0.0

        weights, bias = classifier_weights(model, label_mode=self.label_mode)
        self.register_buffer("warmup_supports", weights.detach().clone())
        warmup_logits = weights @ weights.T
        if bias is not None:
            warmup_logits = warmup_logits + bias.detach().view(1, -1)
        self.register_buffer("warmup_labels", F.one_hot(warmup_logits.argmax(1), self.num_classes).float())
        self.register_buffer("warmup_ent", softmax_entropy(warmup_logits).detach())
        self.supports = self.warmup_supports.detach().clone()
        self.labels = self.warmup_labels.detach().clone()
        self.ent = self.warmup_ent.detach().clone()

        self.model_state = deepcopy(self.model.state_dict())
        self.optimizer_state = deepcopy(self.optimizer.state_dict()) if self.optimizer is not None else None

    def forward(self, x):
        if self.episodic:
            self.reset()
        outputs = None
        for _ in range(self.steps):
            outputs = forward_and_adapt(x, self)
        return outputs

    def reset(self):
        self.model.load_state_dict(self.model_state, strict=True)
        if self.optimizer is not None and self.optimizer_state is not None:
            self.optimizer.load_state_dict(self.optimizer_state)
        self.bn_layers = [module for module in self.model.modules() if isinstance(module, MIDynamicEMABatchNorm1d)]
        self.diagnostics = []
        self._batch_index = 0
        self.n_eff = 0.0
        self.supports = self.warmup_supports.detach().clone()
        self.labels = self.warmup_labels.detach().clone()
        self.ent = self.warmup_ent.detach().clone()

    def set_mixture_weights(self, source_weight, ema_weight, batch_weight):
        for layer in self.bn_layers:
            layer.set_mixture_weights(source_weight, ema_weight, batch_weight)

    def compute_fixed_weights(self, gate):
        if not self.bn_layers:
            return 0.0, 0.0, 0.0
        layer = self.bn_layers[0]
        batch_weight = layer.base_batch_weight * gate
        source_weight = layer.base_source_weight + layer.base_batch_weight * (1.0 - gate)
        ema_weight = layer.base_ema_weight
        total = source_weight + ema_weight + batch_weight
        return source_weight / total, ema_weight / total, batch_weight / total

    def compute_dynamic_weights(self, gate, batch_size):
        self.n_eff += float(batch_size) * float(gate)
        rho = 1.0 - math.exp(-self.n_eff / max(self.rho_k, 1e-12))
        batch_weight = self.w_batch_max * float(gate)
        remain = max(0.0, 1.0 - batch_weight)
        ema_weight = remain * rho
        source_weight = remain * (1.0 - rho)
        return source_weight, ema_weight, batch_weight, rho

    @torch.no_grad()
    def update_ema(self, alpha):
        for layer in self.bn_layers:
            layer.update_ema(alpha)

    def add_diagnostic(self, diagnostic):
        diagnostic["batch_index"] = self._batch_index
        self._batch_index += 1
        self.diagnostics.append(diagnostic)

    def record_batch_labels(self, y_batch):
        if not self.diagnostics:
            return
        labels = y_batch.detach().cpu().reshape(-1).to(torch.long)
        if labels.numel() == 0:
            return
        num_classes = max(int(labels.max().item()) + 1, self.num_classes)
        counts = torch.bincount(labels, minlength=num_classes).tolist()
        total = float(sum(counts))
        max_ratio = float(max(counts) / total) if total else 0.0
        self.diagnostics[-1]["batch_size"] = int(total)
        for class_index, count in enumerate(counts):
            self.diagnostics[-1][f"true_class_{class_index}_count"] = int(count)
            self.diagnostics[-1][f"true_class_{class_index}_ratio"] = float(count / total) if total else 0.0
        self.diagnostics[-1]["true_max_class_ratio"] = max_ratio
        self.diagnostics[-1]["true_num_present_classes"] = int(sum(1 for count in counts if count > 0))
        self.diagnostics[-1]["true_imbalance"] = max_ratio - (1.0 / max(num_classes, 1))

    def get_diagnostics(self):
        return list(self.diagnostics)


@torch.enable_grad()
def forward_and_adapt(x, wrapper):
    model = wrapper.model
    model.train()
    if wrapper.disable_dropout:
        set_dropout_eval(model)

    gate_info = estimate_batch_gate(x, wrapper)
    gate = gate_info["g_mi"] if wrapper.mi_gate else gate_info["diversity_norm"]
    gate = max(0.0, min(1.0, gate)) ** wrapper.mi_gate_power
    gate = wrapper.mi_min_gate + (1.0 - wrapper.mi_min_gate) * gate
    gate = float(max(0.0, min(1.0, gate)))

    batch_size = int(x.size(0))
    if wrapper.dynamic_mixture_weights:
        source_weight, ema_weight, batch_weight, rho = wrapper.compute_dynamic_weights(gate, batch_size)
    else:
        source_weight, ema_weight, batch_weight = wrapper.compute_fixed_weights(gate)
        rho = None
    wrapper.set_mixture_weights(source_weight, ema_weight, batch_weight)

    logits, feature = forward_with_features(model, x)
    if feature is None:
        raise ValueError("dynamix_ema_oftta requires model features. Check return_feature support.")
    class_logits = logits_to_class_logits(logits, wrapper.label_mode)

    adjusted_logits = adjust_classifier(wrapper, feature, class_logits)

    entropy_values = softmax_entropy(class_logits)
    entropy_loss = entropy_values.mean()
    should_update = (
        wrapper.entropy_update
        and wrapper.optimizer is not None
        and gate >= wrapper.gate_threshold
    )
    if should_update:
        loss = entropy_loss * gate if wrapper.loss_gate else entropy_loss
        loss.backward()
        wrapper.optimizer.step()
        wrapper.optimizer.zero_grad()
    elif wrapper.optimizer is not None:
        wrapper.optimizer.zero_grad()

    alpha = (1.0 - wrapper.ema_momentum) * gate if wrapper.gate_aware_ema else (1.0 - wrapper.ema_momentum)
    wrapper.update_ema(alpha)

    diagnostic = {
        "batch_size": batch_size,
        "g_mi": float(gate_info["g_mi"]),
        "effective_mi_gate": float(gate),
        "diversity_norm": float(gate_info["diversity_norm"]),
        "sample_entropy_norm": float(gate_info["sample_entropy_norm"]),
        "w_source": float(source_weight),
        "w_ema": float(ema_weight),
        "w_batch": float(batch_weight),
        "rho": float(rho) if rho is not None else None,
        "n_eff": float(wrapper.n_eff),
        "alpha": float(alpha),
        "entropy_updated": int(should_update),
        "entropy_update_enabled": int(wrapper.entropy_update),
        "loss_entropy": float(entropy_loss.detach().item()),
        "gate_threshold": float(wrapper.gate_threshold),
        "gate_aware_ema": int(wrapper.gate_aware_ema),
        "dynamic_mixture_weights": int(wrapper.dynamic_mixture_weights),
        "support_size": int(wrapper.supports.size(0)),
        "filter_K": int(wrapper.filter_K),
        **prediction_distribution(adjusted_logits),
    }
    wrapper.add_diagnostic(diagnostic)
    return class_logits_to_model_logits(adjusted_logits, wrapper.label_mode)


@torch.no_grad()
def adjust_classifier(wrapper, feature, class_logits):
    yhat = F.one_hot(class_logits.argmax(1), wrapper.num_classes).float()
    ent = softmax_entropy(class_logits)

    wrapper.supports = wrapper.supports.to(feature.device)
    wrapper.labels = wrapper.labels.to(feature.device)
    wrapper.ent = wrapper.ent.to(feature.device)
    wrapper.supports = torch.cat([wrapper.supports, feature.detach()])
    wrapper.labels = torch.cat([wrapper.labels, yhat.detach()])
    wrapper.ent = torch.cat([wrapper.ent, ent.detach()])

    supports, labels = select_supports(wrapper)
    supports = F.normalize(supports, dim=1)
    weights = supports.T @ labels
    return feature @ F.normalize(weights, dim=0)


def select_supports(wrapper):
    ent_s = wrapper.ent
    y_hat = wrapper.labels.argmax(dim=1).long()
    if wrapper.filter_K == -1:
        indices = torch.arange(len(ent_s), device=ent_s.device)
    else:
        indices = []
        all_indices = torch.arange(len(ent_s), device=ent_s.device)
        for class_idx in range(wrapper.num_classes):
            class_indices = all_indices[y_hat == class_idx]
            if class_indices.numel() == 0:
                continue
            _, order = torch.sort(ent_s[class_indices])
            indices.append(class_indices[order][: wrapper.filter_K])
        indices = torch.cat(indices) if indices else all_indices

    wrapper.supports = wrapper.supports[indices]
    wrapper.labels = wrapper.labels[indices]
    wrapper.ent = wrapper.ent[indices]
    return wrapper.supports, wrapper.labels


def collect_params(model):
    params = []
    names = []
    for module_name, module in model.named_modules():
        if isinstance(module, MIDynamicEMABatchNorm1d):
            for param_name, param in module.layer.named_parameters():
                if param_name in ["weight", "bias"]:
                    params.append(param)
                    names.append(f"{module_name}.layer.{param_name}")
    return params, names


def configure_model(model, args):
    model.train()
    model.requires_grad_(False)
    source_weight = getattr(args, "ema_tent_source_weight", 0.2)
    ema_weight = getattr(args, "ema_tent_ema_weight", 0.5)
    batch_weight = getattr(args, "ema_tent_batch_weight", 0.3)
    momentum = getattr(args, "ema_momentum", getattr(args, "ema_tent_momentum", 0.8))

    for parent, name, child in find_bns(model):
        setattr(parent, name, MIDynamicEMABatchNorm1d(child, source_weight, ema_weight, batch_weight, momentum))

    for module in model.modules():
        if isinstance(module, MIDynamicEMABatchNorm1d):
            module.layer.requires_grad_(True)
    if getattr(args, "disable_dropout", False):
        set_dropout_eval(model)
    return model


def find_bns(model):
    replace_mods = []
    queue = [(model, "")]
    while queue:
        parent, prefix = queue.pop(0)
        for child_name, child in parent.named_children():
            module_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.BatchNorm1d):
                replace_mods.append((parent, child_name, child))
            else:
                queue.append((child, module_name))
    return replace_mods
