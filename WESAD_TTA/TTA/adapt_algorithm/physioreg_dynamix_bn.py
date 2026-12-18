"""PhysioReg-DynaMixBN: temporal-stability-gated BN adaptation.

PhysioReg-DynaMixBN extends DynaMixBN by introducing a temporal stability gate.
The gate suppresses current-batch normalization and entropy-based affine updates
when the target stream appears temporally unstable, such as during affective
transitions, motion artifacts, or sensor noise. This design is motivated by
wearable affect recognition, where physiological responses evolve smoothly over
time and do not appear as independent random samples.
"""

from copy import deepcopy
import math

import torch
import torch.nn as nn

from TTA.adapt_algorithm.common import entropy_from_logits, logits_to_class_logits, set_dropout_eval
from TTA.adapt_algorithm.mi_dynamic_ema_tent import MIDynamicEMABatchNorm1d, prediction_distribution


class PhysioRegDynaMixBN(nn.Module):
    """Strict-online DynaMixBN controlled by prediction-distribution stability."""

    def __init__(self, model, optimizer=None, steps=1, episodic=False, label_mode="binary", args=None):
        super().__init__()
        if steps != 1:
            raise ValueError("physioreg_dynamix_bn requires tent_steps=1 for strict online evaluation")
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        self.episodic = episodic
        self.label_mode = label_mode
        self.args = args

        self.num_classes = int(getattr(args, "num_classes", 2))
        self.disable_dropout = bool(getattr(args, "disable_dropout", True))
        self.w_batch_max = float(getattr(args, "w_batch_max", 0.3))
        self.rho_k = float(getattr(args, "rho_k", 128.0))
        self.ema_momentum = float(getattr(args, "ema_momentum", 0.8))
        self.pbar_momentum = float(getattr(args, "pbar_momentum", 0.9))
        self.stability_tau = float(getattr(args, "stability_tau", 0.05))
        self.min_stability_gate = float(getattr(args, "min_stability_gate", 0.05))
        self.entropy_update = bool(getattr(args, "entropy_update", False))
        self.safe_entropy_update = bool(getattr(args, "safe_entropy_update", False))
        self.affine_reg_weight = float(getattr(args, "affine_reg_weight", 0.0))
        self.eps = float(getattr(args, "mi_gate_eps", 1e-12))

        if not 0.0 <= self.w_batch_max <= 1.0:
            raise ValueError("w_batch_max must be in [0, 1]")
        if self.rho_k <= 0.0:
            raise ValueError("rho_k must be positive")
        if not 0.0 <= self.ema_momentum < 1.0:
            raise ValueError("ema_momentum must be in [0, 1)")
        if not 0.0 <= self.pbar_momentum < 1.0:
            raise ValueError("pbar_momentum must be in [0, 1)")
        if self.stability_tau <= 0.0:
            raise ValueError("stability_tau must be positive")
        if not 0.0 <= self.min_stability_gate <= 1.0:
            raise ValueError("min_stability_gate must be in [0, 1]")
        if self.affine_reg_weight < 0.0:
            raise ValueError("affine_reg_weight must be non-negative")
        if self.safe_entropy_update and self.optimizer is None:
            raise ValueError("safe_entropy_update requires an optimizer")

        self.bn_layers = [module for module in model.modules() if isinstance(module, MIDynamicEMABatchNorm1d)]
        self.source_gamma = [layer.layer.weight.detach().clone() for layer in self.bn_layers]
        self.source_beta = [layer.layer.bias.detach().clone() for layer in self.bn_layers]
        self.n_eff = 0.0
        self.pbar_ema = None
        self.diagnostics = []
        self._batch_index = 0
        self.model_state = deepcopy(self.model.state_dict())
        self.optimizer_state = deepcopy(self.optimizer.state_dict()) if self.optimizer is not None else None

    def forward(self, x):
        if self.episodic:
            self.reset()
        return forward_online(x, self)

    def reset(self):
        self.model.load_state_dict(self.model_state, strict=True)
        if self.optimizer is not None and self.optimizer_state is not None:
            self.optimizer.load_state_dict(self.optimizer_state)
        self.bn_layers = [module for module in self.model.modules() if isinstance(module, MIDynamicEMABatchNorm1d)]
        self.n_eff = 0.0
        self.pbar_ema = None
        self.diagnostics = []
        self._batch_index = 0

    def set_mixture_weights(self, source_weight, ema_weight, batch_weight):
        for layer in self.bn_layers:
            layer.set_mixture_weights(source_weight, ema_weight, batch_weight)

    @torch.no_grad()
    def update_ema_once(self):
        alpha = 1.0 - self.ema_momentum
        for layer in self.bn_layers:
            layer.update_ema(alpha)

    def affine_regularization(self):
        if not self.bn_layers:
            return torch.zeros((), device=next(self.model.parameters()).device)
        loss = torch.zeros((), device=self.bn_layers[0].layer.weight.device)
        for layer, source_gamma, source_beta in zip(self.bn_layers, self.source_gamma, self.source_beta):
            loss = loss + (layer.layer.weight - source_gamma.to(loss.device)).pow(2).sum()
            loss = loss + (layer.layer.bias - source_beta.to(loss.device)).pow(2).sum()
        return loss

    def affine_change(self):
        gamma_sq = beta_sq = 0.0
        for layer, source_gamma, source_beta in zip(self.bn_layers, self.source_gamma, self.source_beta):
            gamma = layer.layer.weight.detach()
            beta = layer.layer.bias.detach()
            gamma_sq += float((gamma - source_gamma.to(gamma.device)).pow(2).sum().item())
            beta_sq += float((beta - source_beta.to(beta.device)).pow(2).sum().item())
        return math.sqrt(gamma_sq), math.sqrt(beta_sq)

    def add_diagnostic(self, diagnostic):
        diagnostic["batch_index"] = self._batch_index
        self._batch_index += 1
        self.diagnostics.append(diagnostic)

    def record_batch_labels(self, y_batch):
        """Attach labels for post-hoc analysis only; adaptation never reads them."""
        if not self.diagnostics:
            return
        labels = y_batch.detach().cpu().reshape(-1).long()
        counts = torch.bincount(labels, minlength=self.num_classes).tolist()
        total = float(sum(counts))
        for class_index, count in enumerate(counts):
            self.diagnostics[-1][f"true_class_{class_index}_count"] = int(count)
            self.diagnostics[-1][f"true_class_{class_index}_ratio"] = float(count / total) if total else 0.0

    def get_diagnostics(self):
        return list(self.diagnostics)


@torch.no_grad()
def _probe_distribution(x, wrapper):
    """Predict p_bar using only source and past target-EMA BN statistics."""
    rho_before = 1.0 - math.exp(-wrapper.n_eff / max(wrapper.rho_k, wrapper.eps))
    wrapper.set_mixture_weights(1.0 - rho_before, rho_before, 0.0)
    outputs = wrapper.model(x)
    if isinstance(outputs, tuple):
        outputs = outputs[0]
    class_logits = logits_to_class_logits(outputs, wrapper.label_mode)
    probs = torch.softmax(class_logits, dim=1).clamp_min(wrapper.eps)
    p_bar = probs.mean(dim=0)
    diversity = -(p_bar * p_bar.log()).sum()
    log_classes = math.log(max(int(p_bar.numel()), 2))
    diversity_gate = float((diversity / log_classes).clamp(0.0, 1.0).item())
    return p_bar.detach(), diversity_gate


@torch.no_grad()
def _temporal_stability(p_bar, wrapper):
    if wrapper.pbar_ema is None:
        js_value = 0.0
        stability = 1.0
    else:
        previous = wrapper.pbar_ema.to(p_bar.device).clamp_min(wrapper.eps)
        current = p_bar.clamp_min(wrapper.eps)
        mixture = (0.5 * (current + previous)).clamp_min(wrapper.eps)
        js = 0.5 * (current * (current.log() - mixture.log())).sum()
        js = js + 0.5 * (previous * (previous.log() - mixture.log())).sum()
        js_value = float(js.clamp_min(0.0).item())
        stability = math.exp(-js_value / wrapper.stability_tau)
    stability = float(max(wrapper.min_stability_gate, min(1.0, stability)))
    if wrapper.pbar_ema is None:
        wrapper.pbar_ema = p_bar.detach().clone()
    else:
        wrapper.pbar_ema.mul_(wrapper.pbar_momentum).add_(p_bar.detach(), alpha=1.0 - wrapper.pbar_momentum)
    return stability, js_value


@torch.enable_grad()
def forward_online(x, wrapper):
    """Evaluate batch t, then adapt affine parameters for batch t+1 onward."""
    wrapper.model.train()
    if wrapper.disable_dropout:
        set_dropout_eval(wrapper.model)

    p_bar, diversity_gate = _probe_distribution(x, wrapper)
    stability_gate, js_value = _temporal_stability(p_bar, wrapper)
    current_gate = diversity_gate * stability_gate
    ema_evidence_gate = stability_gate

    batch_size = int(x.size(0))
    wrapper.n_eff += batch_size * ema_evidence_gate
    rho = 1.0 - math.exp(-wrapper.n_eff / max(wrapper.rho_k, wrapper.eps))
    batch_weight = wrapper.w_batch_max * current_gate
    remain = max(0.0, 1.0 - batch_weight)
    ema_weight = remain * rho
    source_weight = remain * (1.0 - rho)
    wrapper.set_mixture_weights(source_weight, ema_weight, batch_weight)

    outputs = wrapper.model(x)
    if isinstance(outputs, tuple):
        outputs = outputs[0]
    class_logits = logits_to_class_logits(outputs, wrapper.label_mode)
    entropy_loss = entropy_from_logits(outputs, wrapper.label_mode).mean()
    entropy_weight = current_gate
    affine_reg_loss = wrapper.affine_regularization()
    should_update = bool(wrapper.safe_entropy_update)
    if should_update:
        total_loss = entropy_weight * entropy_loss + wrapper.affine_reg_weight * affine_reg_loss
        wrapper.optimizer.zero_grad()
        total_loss.backward()
        wrapper.optimizer.step()
        wrapper.optimizer.zero_grad()
    else:
        total_loss = entropy_weight * entropy_loss.detach()

    # The final evaluation forward above supplies the one real batch statistic
    # used for this arrival. The probe never updates EMA state.
    wrapper.update_ema_once()
    gamma_l2, beta_l2 = wrapper.affine_change()
    pred_info = prediction_distribution(class_logits.detach())
    diagnostic = {
        "batch_size": batch_size,
        "diversity_gate": float(diversity_gate),
        "temporal_stability_gate": float(stability_gate),
        "current_gate": float(current_gate),
        "ema_evidence_gate": float(ema_evidence_gate),
        "w_source": float(source_weight),
        "w_ema": float(ema_weight),
        "w_batch": float(batch_weight),
        "rho": float(rho),
        "n_eff": float(wrapper.n_eff),
        "js_to_pbar_ema": float(js_value),
        "entropy_update_enabled": int(should_update),
        "safe_entropy_update": int(wrapper.safe_entropy_update),
        "entropy_weight": float(entropy_weight),
        "loss_entropy": float(entropy_loss.detach().item()),
        "affine_reg_loss": float(affine_reg_loss.detach().item()),
        "total_loss": float(total_loss.detach().item()),
        "gamma_l2": float(gamma_l2),
        "beta_l2": float(beta_l2),
        **pred_info,
    }
    wrapper.add_diagnostic(diagnostic)
    return outputs.detach()


def configure_model(model, args):
    """Replace BN1d and enable affine gradients only for safe entropy mode."""
    model.train()
    model.requires_grad_(False)
    source_weight = float(getattr(args, "ema_tent_source_weight", 0.2))
    ema_weight = float(getattr(args, "ema_tent_ema_weight", 0.5))
    batch_weight = float(getattr(args, "ema_tent_batch_weight", 0.3))
    momentum = float(getattr(args, "ema_momentum", 0.8))
    for parent, name, child in find_bns(model):
        setattr(parent, name, MIDynamicEMABatchNorm1d(child, source_weight, ema_weight, batch_weight, momentum))
    update_affine = bool(getattr(args, "safe_entropy_update", False))
    for module in model.modules():
        if isinstance(module, MIDynamicEMABatchNorm1d):
            module.layer.weight.requires_grad_(update_affine)
            module.layer.bias.requires_grad_(update_affine)
    if bool(getattr(args, "disable_dropout", True)):
        set_dropout_eval(model)
    if not any(isinstance(module, MIDynamicEMABatchNorm1d) for module in model.modules()):
        raise AssertionError("physioreg_dynamix_bn requires BatchNorm1d layers")
    return model


def collect_params(model):
    params, names = [], []
    for module_name, module in model.named_modules():
        if isinstance(module, MIDynamicEMABatchNorm1d):
            for parameter_name in ("weight", "bias"):
                parameter = getattr(module.layer, parameter_name)
                if parameter.requires_grad:
                    params.append(parameter)
                    names.append(f"{module_name}.layer.{parameter_name}")
    return params, names


def find_bns(model):
    found = []
    queue = [model]
    while queue:
        parent = queue.pop(0)
        for child_name, child in parent.named_children():
            if isinstance(child, nn.BatchNorm1d):
                found.append((parent, child_name, child))
            else:
                queue.append(child)
    return found
