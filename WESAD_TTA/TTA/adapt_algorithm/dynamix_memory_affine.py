"""Online DynaMixBN with memory-based BN affine adaptation.

For batch t, logits are produced before x_t enters memory and before any
gradient update using x_t. The evaluated samples are then stored and replayed;
those updates affect batch t+1 and later only.
"""

from collections import deque
from copy import deepcopy
import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from TTA.adapt_algorithm.common import (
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


AFFINE_UPDATE_MODES = {"none", "gamma_only", "beta_only", "gamma_beta"}
MEMORY_SAMPLE_MODES = {"recent", "random", "low_entropy"}
MEMORY_QUEUE_MODES = {"hard", "soft"}
ONLINE_UPDATE_MODES = {"predict_then_adapt", "adapt_then_predict"}
COVERAGE_STEPS_MODES = {"fixed", "scale"}


class ClasswiseOnlineMemory:
    """Bounded class-wise queues containing raw inputs and prediction metadata."""

    def __init__(self, num_classes, size_per_class):
        if num_classes <= 0 or size_per_class <= 0:
            raise ValueError("num_classes and memory_size_per_class must be positive")
        self.num_classes = int(num_classes)
        self.size_per_class = int(size_per_class)
        self.queues = [deque(maxlen=self.size_per_class) for _ in range(self.num_classes)]
        self.sequence = 0

    def clear(self):
        for queue in self.queues:
            queue.clear()
        self.sequence = 0

    def candidate_entries(
        self,
        x,
        probs,
        entropy,
        confidence_threshold,
        queue_mode="hard",
        soft_queue_threshold=0.25,
        soft_queue_topk=2,
    ):
        x_cpu = x.detach().cpu()
        probs_cpu = probs.detach().cpu()
        entropy_cpu = entropy.detach().cpu()
        entries = []
        for sample_index, (sample, sample_probs, ent) in enumerate(zip(x_cpu, probs_cpu, entropy_cpu)):
            conf_value, argmax = sample_probs.max(dim=0)
            conf_value = float(conf_value.item())
            argmax_label = int(argmax.item())
            if conf_value < confidence_threshold:
                continue
            if queue_mode == "hard":
                queue_classes = [argmax_label]
            elif queue_mode == "soft":
                topk = min(max(int(soft_queue_topk), 1), self.num_classes)
                _, top_indices = torch.topk(sample_probs, k=topk)
                queue_classes = [
                    int(index.item())
                    for index in top_indices
                    if float(sample_probs[index].item()) >= soft_queue_threshold
                ]
            else:
                raise ValueError(f"Unknown memory_queue_mode: {queue_mode}")
            for queue_class in queue_classes:
                entries.append({
                    "x": sample.clone(),
                    "pseudo_label": queue_class,
                    "argmax_label": argmax_label,
                    "class_probability": float(sample_probs[queue_class].item()),
                    "confidence": conf_value,
                    "entropy": float(ent.item()),
                    "sequence": self.sequence + sample_index,
                    "soft_assignment": int(queue_mode == "soft"),
                })
        return entries

    def add_entries(self, entries, observed_batch_size):
        for entry in entries:
            self.queues[entry["pseudo_label"]].append(entry)
        self.sequence += int(observed_batch_size)
        return len(entries)

    def add_batch(self, x, probs, entropy, confidence_threshold, queue_mode, soft_queue_threshold, soft_queue_topk):
        entries = self.candidate_entries(
            x,
            probs,
            entropy,
            confidence_threshold,
            queue_mode,
            soft_queue_threshold,
            soft_queue_topk,
        )
        return self.add_entries(entries, x.size(0))

    def sizes(self):
        return [len(queue) for queue in self.queues]

    def soft_sizes(self):
        return [sum(int(entry.get("soft_assignment", 0)) for entry in queue) for queue in self.queues]

    def __len__(self):
        return len({entry["sequence"] for queue in self.queues for entry in queue})

    def size_with(self, extra_entries):
        sequences = {entry["sequence"] for queue in self.queues for entry in queue}
        sequences.update(entry["sequence"] for entry in extra_entries)
        return len(sequences)

    @staticmethod
    def _sample(entries, count, mode):
        entries = list(entries)
        count = min(int(count), len(entries))
        if count <= 0:
            return []
        if mode == "recent":
            return sorted(entries, key=lambda item: item["sequence"], reverse=True)[:count]
        if mode == "random":
            return random.sample(entries, count)
        if mode == "low_entropy":
            return sorted(
                entries,
                key=lambda item: (item["entropy"], -item.get("class_probability", 0.0), -item["sequence"]),
            )[:count]
        raise ValueError(f"Unknown memory_sample_mode: {mode}")

    def replay_entries(self, balanced, samples_per_class, batch_size, mode, extra_entries=None):
        combined = [list(queue) for queue in self.queues]
        for entry in extra_entries or []:
            combined[entry["pseudo_label"]].append(entry)
        if balanced:
            selected = []
            for queue in combined:
                selected.extend(self._sample(queue, samples_per_class, mode))
            return selected
        all_entries = [entry for queue in combined for entry in queue]
        return self._sample(all_entries, batch_size, mode)


class DynaMixMemoryAffine(nn.Module):
    """Strict-online DynaMixBN with post-evaluation replay adaptation."""

    def __init__(self, model, optimizer=None, steps=1, episodic=False, label_mode="binary", args=None):
        super().__init__()
        if steps != 1:
            raise ValueError("dynamix_memory_affine requires tent_steps=1 for strict online evaluation")
        self.model = model
        self.optimizer = optimizer
        self.steps = steps
        self.episodic = episodic
        self.label_mode = label_mode
        self.args = args

        self.num_classes = int(getattr(args, "num_classes", 2))
        self.disable_dropout = bool(getattr(args, "disable_dropout", True))
        self.dynamic_mixture_weights = bool(getattr(args, "dynamic_mixture_weights", True))
        self.mi_gate = bool(getattr(args, "mi_gate", False))
        self.gate_aware_ema = bool(getattr(args, "gate_aware_ema", False))
        self.gate_threshold = float(getattr(args, "gate_threshold", 0.2))
        self.mi_gate_power = float(getattr(args, "mi_gate_power", 1.0))
        self.mi_min_gate = float(getattr(args, "mi_min_gate", 0.0))
        self.probe_batch_weight = float(getattr(args, "mi_probe_batch_weight", 0.0))
        self.w_batch_max = float(getattr(args, "w_batch_max", 0.3))
        self.rho_k = float(getattr(args, "rho_k", 128.0))
        self.ema_momentum = float(getattr(args, "ema_momentum", 0.8))
        self.eps = float(getattr(args, "mi_gate_eps", 1e-12))

        self.memory_enabled = bool(getattr(args, "memory_enabled", True))
        self.memory_size_per_class = int(getattr(args, "memory_size_per_class", 64))
        self.memory_samples_per_class = int(getattr(args, "memory_samples_per_class", 8))
        self.memory_batch_size = int(getattr(args, "memory_batch_size", 24))
        self.memory_min_samples = int(getattr(args, "memory_min_samples", 8))
        self.memory_balanced = bool(getattr(args, "memory_balanced", True))
        self.memory_sample_mode = str(getattr(args, "memory_sample_mode", "low_entropy"))
        self.confidence_threshold = float(getattr(args, "confidence_threshold", 0.45))
        self.memory_adapt_steps = int(getattr(args, "memory_adapt_steps", 5))
        self.memory_warmup_batches = int(getattr(args, "memory_warmup_batches", 0))
        self.memory_tent_lr = float(getattr(args, "memory_tent_lr", 1e-3))
        self.affine_update_mode = str(getattr(args, "affine_update_mode", "gamma_only"))
        self.online_update_mode = str(getattr(args, "online_update_mode", "predict_then_adapt"))
        self.memory_queue_mode = str(getattr(args, "memory_queue_mode", "hard"))
        self.soft_queue_threshold = float(getattr(args, "soft_queue_threshold", 0.25))
        self.soft_queue_topk = int(getattr(args, "soft_queue_topk", 2))
        self.coverage_aware_update = bool(getattr(args, "coverage_aware_update", False))
        self.coverage_lr_power = float(getattr(args, "coverage_lr_power", 1.0))
        self.coverage_steps_mode = str(getattr(args, "coverage_steps_mode", "scale"))
        self.min_coverage_ratio = float(getattr(args, "min_coverage_ratio", 0.34))

        self.use_entropy_loss = bool(getattr(args, "use_entropy_loss", True))
        self.entropy_weight = float(getattr(args, "entropy_weight", 1.0))
        self.use_memory_diversity_loss = bool(getattr(args, "use_memory_diversity_loss", True))
        self.diversity_weight = float(getattr(args, "diversity_weight", 0.1))
        self.use_topology_loss = bool(getattr(args, "use_topology_loss", False))
        self.topology_weight = float(getattr(args, "topology_weight", 0.0))
        self.topology_margin = float(getattr(args, "topology_margin", 0.2))
        self.use_affine_reg = bool(getattr(args, "use_affine_reg", False))
        self.affine_reg_weight = float(getattr(args, "affine_reg_weight", 0.0))

        if self.affine_update_mode not in AFFINE_UPDATE_MODES:
            raise ValueError(f"Unknown affine_update_mode: {self.affine_update_mode}")
        if self.memory_sample_mode not in MEMORY_SAMPLE_MODES:
            raise ValueError(f"Unknown memory_sample_mode: {self.memory_sample_mode}")
        if self.memory_queue_mode not in MEMORY_QUEUE_MODES:
            raise ValueError(f"Unknown memory_queue_mode: {self.memory_queue_mode}")
        if self.online_update_mode not in ONLINE_UPDATE_MODES:
            raise ValueError(f"Unknown online_update_mode: {self.online_update_mode}")
        if self.coverage_steps_mode not in COVERAGE_STEPS_MODES:
            raise ValueError(f"Unknown coverage_steps_mode: {self.coverage_steps_mode}")
        if self.memory_adapt_steps < 0:
            raise ValueError("memory_adapt_steps must be non-negative")
        if self.memory_warmup_batches < 0:
            raise ValueError("memory_warmup_batches must be non-negative")
        if self.soft_queue_topk <= 0:
            raise ValueError("soft_queue_topk must be positive")
        if self.coverage_lr_power < 0.0:
            raise ValueError("coverage_lr_power must be non-negative")
        if not 0.0 <= self.min_coverage_ratio <= 1.0:
            raise ValueError("min_coverage_ratio must be in [0, 1]")

        self.bn_layers = [module for module in model.modules() if isinstance(module, MIDynamicEMABatchNorm1d)]
        self.memory = ClasswiseOnlineMemory(self.num_classes, self.memory_size_per_class)
        self.diagnostics = []
        self._batch_index = 0
        self.n_eff = 0.0
        self._last_eval_pseudo = None

        self.source_gamma = [layer.layer.weight.detach().clone() for layer in self.bn_layers]
        self.source_beta = [layer.layer.bias.detach().clone() for layer in self.bn_layers]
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
        self.memory.clear()
        self.diagnostics = []
        self._batch_index = 0
        self.n_eff = 0.0
        self._last_eval_pseudo = None

    def set_mixture_weights(self, source_weight, ema_weight, batch_weight):
        for layer in self.bn_layers:
            layer.set_mixture_weights(source_weight, ema_weight, batch_weight)

    def compute_fixed_weights(self, gate):
        if not self.bn_layers:
            return 1.0, 0.0, 0.0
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
        return remain * (1.0 - rho), remain * rho, batch_weight, rho

    @torch.no_grad()
    def update_ema_once(self, alpha):
        for layer in self.bn_layers:
            layer.update_ema(alpha)

    def add_memory_batch(self, x, probs, entropy, feature=None):
        """Store an evaluated batch; subclasses may also use its feature."""
        return self.memory.add_batch(
            x,
            probs,
            entropy,
            self.confidence_threshold,
            self.memory_queue_mode,
            self.soft_queue_threshold,
            self.soft_queue_topk,
        )

    def affine_change(self):
        gamma_sq = beta_sq = gamma_source_sq = beta_source_sq = 0.0
        for layer, source_gamma, source_beta in zip(self.bn_layers, self.source_gamma, self.source_beta):
            gamma = layer.layer.weight.detach()
            beta = layer.layer.bias.detach()
            gamma_sq += float((gamma - source_gamma.to(gamma.device)).pow(2).sum().item())
            beta_sq += float((beta - source_beta.to(beta.device)).pow(2).sum().item())
            gamma_source_sq += float(source_gamma.pow(2).sum().item())
            beta_source_sq += float(source_beta.pow(2).sum().item())
        gamma_l2 = math.sqrt(gamma_sq)
        beta_l2 = math.sqrt(beta_sq)
        return {
            "gamma_l2_change": gamma_l2,
            "beta_l2_change": beta_l2,
            "gamma_relative_l2_change": gamma_l2 / max(math.sqrt(gamma_source_sq), 1e-12),
            "beta_relative_l2_change": beta_l2 / max(math.sqrt(beta_source_sq), 1e-12),
        }

    def affine_regularization(self):
        loss = None
        for layer, source_gamma, source_beta in zip(self.bn_layers, self.source_gamma, self.source_beta):
            terms = []
            if self.affine_update_mode in {"gamma_only", "gamma_beta"}:
                terms.append((layer.layer.weight - source_gamma.to(layer.layer.weight.device)).pow(2).mean())
            if self.affine_update_mode in {"beta_only", "gamma_beta"}:
                terms.append((layer.layer.bias - source_beta.to(layer.layer.bias.device)).pow(2).mean())
            for term in terms:
                loss = term if loss is None else loss + term
        if loss is None:
            device = next(self.model.parameters()).device
            return torch.zeros((), device=device)
        return loss

    def add_diagnostic(self, diagnostic):
        diagnostic["batch_index"] = self._batch_index
        self._batch_index += 1
        self.diagnostics.append(diagnostic)

    def record_batch_labels(self, y_batch):
        if not self.diagnostics:
            return
        labels = y_batch.detach().cpu().reshape(-1).long()
        counts = torch.bincount(labels, minlength=self.num_classes).tolist()
        total = float(sum(counts))
        for class_index, count in enumerate(counts):
            self.diagnostics[-1][f"true_class_{class_index}_count"] = int(count)
            self.diagnostics[-1][f"true_class_{class_index}_ratio"] = float(count / total) if total else 0.0
        self.diagnostics[-1]["true_max_class_ratio"] = float(max(counts) / total) if total else 0.0
        self.diagnostics[-1]["true_num_present_classes"] = int(sum(count > 0 for count in counts))
        predictions = self._last_eval_pseudo
        if predictions is not None and predictions.numel() == labels.numel():
            predictions = predictions.reshape(-1).long()
            self.diagnostics[-1]["batch_correct_count"] = int((predictions == labels).sum().item())
            self.diagnostics[-1]["batch_accuracy"] = float((predictions == labels).float().mean().item())
            for true_class in range(self.num_classes):
                for pred_class in range(self.num_classes):
                    value = int(((labels == true_class) & (predictions == pred_class)).sum().item())
                    self.diagnostics[-1][f"confusion_true_{true_class}_pred_{pred_class}"] = value

    def get_diagnostics(self):
        return list(self.diagnostics)


def _effective_gate(gate_info, wrapper):
    gate = gate_info["g_mi"] if wrapper.mi_gate else gate_info["diversity_norm"]
    gate = max(0.0, min(1.0, gate)) ** wrapper.mi_gate_power
    gate = wrapper.mi_min_gate + (1.0 - wrapper.mi_min_gate) * gate
    return float(max(0.0, min(1.0, gate)))


def _topology_loss(feature, pseudo, margin):
    centroids = []
    for class_index in pseudo.unique(sorted=True):
        mask = pseudo == class_index
        if mask.any():
            centroids.append(F.normalize(feature[mask].mean(dim=0), dim=0))
    if len(centroids) < 2:
        return feature.sum() * 0.0
    penalties = []
    for left in range(len(centroids)):
        for right in range(left + 1, len(centroids)):
            similarity = F.cosine_similarity(centroids[left], centroids[right], dim=0)
            penalties.append(F.relu(similarity - margin).pow(2))
    return torch.stack(penalties).mean()


def _loss_terms(wrapper, class_logits, feature, replay_pseudo):
    zero = class_logits.sum() * 0.0
    entropy_loss = softmax_entropy(class_logits).mean() if wrapper.use_entropy_loss else zero
    if wrapper.use_memory_diversity_loss:
        mean_prob = torch.softmax(class_logits, dim=1).mean(dim=0).clamp_min(wrapper.eps)
        diversity_loss = (mean_prob * mean_prob.log()).sum()
    else:
        diversity_loss = zero
    if wrapper.use_topology_loss and feature is not None:
        topology_loss = _topology_loss(feature, replay_pseudo, wrapper.topology_margin)
    else:
        topology_loss = zero
    affine_reg_loss = wrapper.affine_regularization() if wrapper.use_affine_reg else zero
    total_loss = (
        wrapper.entropy_weight * entropy_loss
        + wrapper.diversity_weight * diversity_loss
        + wrapper.topology_weight * topology_loss
        + wrapper.affine_reg_weight * affine_reg_loss
    )
    return entropy_loss, diversity_loss, topology_loss, affine_reg_loss, total_loss


def _replay_update(wrapper, replay_x, replay_pseudo, effective_lr, effective_steps):
    totals = {"entropy": 0.0, "diversity": 0.0, "topology": 0.0, "affine_reg": 0.0, "total": 0.0}
    previous_lrs = [group["lr"] for group in wrapper.optimizer.param_groups]
    for group in wrapper.optimizer.param_groups:
        group["lr"] = effective_lr
    for _ in range(effective_steps):
        logits, feature = forward_with_features(wrapper.model, replay_x)
        class_logits = logits_to_class_logits(logits, wrapper.label_mode)
        terms = _loss_terms(wrapper, class_logits, feature, replay_pseudo)
        entropy_loss, diversity_loss, topology_loss, affine_reg_loss, total_loss = terms
        wrapper.optimizer.zero_grad()
        total_loss.backward()
        wrapper.optimizer.step()
        for key, value in zip(totals, terms):
            totals[key] += float(value.detach().item())
    for group, previous_lr in zip(wrapper.optimizer.param_groups, previous_lrs):
        group["lr"] = previous_lr
    divisor = max(effective_steps, 1)
    return {key: value / divisor for key, value in totals.items()}


def _prediction_metadata(logits, label_mode, eps):
    class_logits = logits_to_class_logits(logits, label_mode)
    probs = torch.softmax(class_logits.detach(), dim=1)
    confidence, pseudo = probs.max(dim=1)
    entropy = -(probs * probs.clamp_min(eps).log()).sum(dim=1)
    return class_logits, probs, confidence, pseudo, entropy


def _temporary_current_entries(wrapper, x, probs, entropy):
    return wrapper.memory.candidate_entries(
        x,
        probs,
        entropy,
        wrapper.confidence_threshold,
        wrapper.memory_queue_mode,
        wrapper.soft_queue_threshold,
        wrapper.soft_queue_topk,
    )


def _unfiltered_current_entries(wrapper, x, probs, entropy):
    confidence, pseudo = probs.max(dim=1)
    entries = []
    for index, (sample, label, conf, ent) in enumerate(zip(x, pseudo, confidence, entropy)):
        label_value = int(label.item())
        entries.append({
            "x": sample.detach().cpu(),
            "pseudo_label": label_value,
            "argmax_label": label_value,
            "class_probability": float(conf.item()),
            "confidence": float(conf.item()),
            "entropy": float(ent.item()),
            "sequence": wrapper.memory.sequence + index,
            "soft_assignment": 0,
        })
    return entries


def _coverage_schedule(wrapper, replay_counts):
    replay_num_classes = sum(count > 0 for count in replay_counts)
    coverage_ratio = replay_num_classes / max(wrapper.num_classes, 1)
    if not replay_num_classes:
        return coverage_ratio, 0.0, 0
    if not wrapper.coverage_aware_update:
        return coverage_ratio, wrapper.memory_tent_lr, wrapper.memory_adapt_steps
    lr_factor = max(wrapper.min_coverage_ratio, coverage_ratio ** wrapper.coverage_lr_power)
    effective_lr = wrapper.memory_tent_lr * lr_factor
    if wrapper.coverage_steps_mode == "scale":
        step_factor = max(wrapper.min_coverage_ratio, coverage_ratio)
        effective_steps = max(1, round(wrapper.memory_adapt_steps * step_factor))
    else:
        effective_steps = wrapper.memory_adapt_steps
    return coverage_ratio, effective_lr, effective_steps


def _prepare_replay(wrapper, x, probs, entropy, extra_entries=None):
    skipped_reason = ""
    if wrapper._batch_index < wrapper.memory_warmup_batches:
        return [], "memory_warmup"
    if wrapper.memory_enabled:
        extra_entries = extra_entries or []
        if wrapper.memory.size_with(extra_entries) < wrapper.memory_min_samples:
            return [], "memory_min_samples"
        entries = wrapper.memory.replay_entries(
            wrapper.memory_balanced,
            wrapper.memory_samples_per_class,
            wrapper.memory_batch_size,
            wrapper.memory_sample_mode,
            extra_entries=extra_entries,
        )
    else:
        entries = _unfiltered_current_entries(wrapper, x, probs, entropy)
    if wrapper.affine_update_mode == "none" or wrapper.optimizer is None:
        return [], "affine_disabled"
    if wrapper.memory_adapt_steps == 0:
        return [], "adapt_steps_zero"
    if not any((wrapper.use_entropy_loss, wrapper.use_memory_diversity_loss, wrapper.use_topology_loss, wrapper.use_affine_reg)):
        return [], "no_loss_enabled"
    if not entries:
        skipped_reason = "empty_replay"
    return entries, skipped_reason


def _apply_replay(wrapper, x, replay_entries):
    replay_counts = [0] * wrapper.num_classes
    losses = {"entropy": 0.0, "diversity": 0.0, "topology": 0.0, "affine_reg": 0.0, "total": 0.0}
    if not replay_entries:
        return replay_counts, losses, 0.0, 0.0, 0, False
    replay_x = torch.stack([entry["x"] for entry in replay_entries]).to(x.device)
    replay_pseudo = torch.tensor(
        [entry["pseudo_label"] for entry in replay_entries], device=x.device, dtype=torch.long
    )
    replay_counts = torch.bincount(replay_pseudo, minlength=wrapper.num_classes).detach().cpu().tolist()
    coverage_ratio, effective_lr, effective_steps = _coverage_schedule(wrapper, replay_counts)
    if effective_steps > 0:
        losses = _replay_update(wrapper, replay_x, replay_pseudo, effective_lr, effective_steps)
        return replay_counts, losses, coverage_ratio, effective_lr, effective_steps, True
    return replay_counts, losses, coverage_ratio, effective_lr, effective_steps, False


@torch.enable_grad()
def forward_online(x, wrapper):
    """Run one batch under the configured causal online update order."""
    wrapper.model.train()
    if wrapper.disable_dropout:
        set_dropout_eval(wrapper.model)

    gate_info = estimate_batch_gate(x, wrapper)
    gate = _effective_gate(gate_info, wrapper)
    temporal_hook = getattr(wrapper, "update_temporal_stability", None)
    if callable(temporal_hook):
        temporal_hook(gate_info)
    if wrapper.dynamic_mixture_weights:
        source_weight, ema_weight, batch_weight, rho = wrapper.compute_dynamic_weights(gate, x.size(0))
    else:
        source_weight, ema_weight, batch_weight = wrapper.compute_fixed_weights(gate)
        rho = None
    wrapper.set_mixture_weights(source_weight, ema_weight, batch_weight)
    alpha = (1.0 - wrapper.ema_momentum) * gate if wrapper.gate_aware_ema else (1.0 - wrapper.ema_momentum)
    memory_added_entries = 0
    gamma_before_replay = [layer.layer.weight.detach().clone() for layer in wrapper.bn_layers]
    beta_before_replay = [layer.layer.bias.detach().clone() for layer in wrapper.bn_layers]
    ema_before = [(layer.ema_mean.detach().clone(), layer.ema_var.detach().clone()) for layer in wrapper.bn_layers]

    if wrapper.online_update_mode == "predict_then_adapt":
        # Return this pre-update prediction. The evaluated samples are then
        # stored and replayed for batch t+1 and later.
        eval_logits, eval_feature = forward_with_features(wrapper.model, x)
        eval_class_logits, eval_probs, _, _, entropy = _prediction_metadata(
            eval_logits, wrapper.label_mode, wrapper.eps
        )
        wrapper.update_ema_once(alpha)
        if wrapper.memory_enabled:
            memory_added_entries = wrapper.add_memory_batch(x, eval_probs, entropy, eval_feature)
        replay_entries, skipped_reason = _prepare_replay(wrapper, x, eval_probs, entropy)
        if not wrapper.memory_enabled and gate < wrapper.gate_threshold:
            replay_entries, skipped_reason = [], "gate_threshold"
        replay_result = _apply_replay(wrapper, x, replay_entries)
    else:
        # The provisional prediction is unlabeled and only creates temporary
        # candidates. It is never returned or committed to memory.
        provisional_logits, _ = forward_with_features(wrapper.model, x)
        _, provisional_probs, _, _, provisional_entropy = _prediction_metadata(
            provisional_logits, wrapper.label_mode, wrapper.eps
        )
        temporary_entries = (
            _temporary_current_entries(wrapper, x, provisional_probs, provisional_entropy)
            if wrapper.memory_enabled
            else None
        )
        replay_entries, skipped_reason = _prepare_replay(
            wrapper,
            x,
            provisional_probs,
            provisional_entropy,
            extra_entries=temporary_entries,
        )
        if not wrapper.memory_enabled and gate < wrapper.gate_threshold:
            replay_entries, skipped_reason = [], "gate_threshold"
        replay_result = _apply_replay(wrapper, x, replay_entries)
        # Final prediction is made after adapting with past memory plus x_t.
        # This forward restores last_batch stats to the real arriving batch.
        eval_logits, eval_feature = forward_with_features(wrapper.model, x)
        eval_class_logits, eval_probs, _, _, entropy = _prediction_metadata(
            eval_logits, wrapper.label_mode, wrapper.eps
        )
        wrapper.update_ema_once(alpha)
        if wrapper.memory_enabled:
            memory_added_entries = wrapper.add_memory_batch(x, eval_probs, entropy, eval_feature)

    replay_counts, losses, coverage_ratio, effective_lr, effective_steps, entropy_updated = replay_result

    gamma_update_sq = beta_update_sq = 0.0
    for layer, old_gamma, old_beta in zip(wrapper.bn_layers, gamma_before_replay, beta_before_replay):
        gamma_update_sq += float((layer.layer.weight.detach() - old_gamma).pow(2).sum().item())
        beta_update_sq += float((layer.layer.bias.detach() - old_beta).pow(2).sum().item())
    ema_mean_update_sq = ema_var_update_sq = 0.0
    for layer, (old_mean, old_var) in zip(wrapper.bn_layers, ema_before):
        ema_mean_update_sq += float((layer.ema_mean.detach() - old_mean).pow(2).sum().item())
        ema_var_update_sq += float((layer.ema_var.detach() - old_var).pow(2).sum().item())

    current_sequence_start = max(0, wrapper.memory.sequence - int(x.size(0)))
    replay_current_count = sum(int(entry["sequence"] >= current_sequence_start) for entry in replay_entries)
    replay_past_count = len(replay_entries) - replay_current_count
    replay_ages = [max(0, wrapper.memory.sequence - 1 - int(entry["sequence"])) for entry in replay_entries]
    replay_entropies = [float(entry["entropy"]) for entry in replay_entries]
    replay_confidences = [float(entry["confidence"]) for entry in replay_entries]

    memory_sizes = wrapper.memory.sizes()
    soft_memory_sizes = wrapper.memory.soft_sizes()
    pred_info = prediction_distribution(eval_class_logits.detach())
    diagnostic = {
        "batch_size": int(x.size(0)),
        "g_mi": float(gate_info["g_mi"]),
        "gate": gate,
        "effective_mi_gate": gate,
        "diversity_norm": float(gate_info["diversity_norm"]),
        "sample_entropy_norm": float(gate_info["sample_entropy_norm"]),
        "w_source": float(source_weight),
        "w_ema": float(ema_weight),
        "w_batch": float(batch_weight),
        "rho": float(rho) if rho is not None else None,
        "n_eff": float(wrapper.n_eff),
        "alpha": float(alpha),
        "memory_total_size": int(len(wrapper.memory)),
        "memory_added_entries": int(memory_added_entries),
        "replay_batch_size": int(sum(replay_counts)),
        "replay_num_classes": int(sum(count > 0 for count in replay_counts)),
        "replay_unique_samples": int(len({entry["sequence"] for entry in replay_entries})),
        "replay_current_batch_count": int(replay_current_count),
        "replay_past_count": int(replay_past_count),
        "replay_current_batch_ratio": float(replay_current_count / len(replay_entries)) if replay_entries else 0.0,
        "replay_age_samples_mean": float(sum(replay_ages) / len(replay_ages)) if replay_ages else 0.0,
        "replay_entropy_mean": float(sum(replay_entropies) / len(replay_entropies)) if replay_entropies else 0.0,
        "replay_confidence_mean": float(sum(replay_confidences) / len(replay_confidences)) if replay_confidences else 0.0,
        "entropy_loss": losses["entropy"],
        "diversity_loss": losses["diversity"],
        "topology_loss": losses["topology"],
        "affine_reg_loss": losses["affine_reg"],
        "total_loss": losses["total"],
        "memory_adapt_steps": int(wrapper.memory_adapt_steps),
        "memory_warmup_batches": int(wrapper.memory_warmup_batches),
        "memory_tent_lr": float(wrapper.memory_tent_lr),
        "online_update_mode": wrapper.online_update_mode,
        "memory_queue_mode": wrapper.memory_queue_mode,
        "soft_queue_threshold": float(wrapper.soft_queue_threshold),
        "soft_queue_topk": int(wrapper.soft_queue_topk),
        "coverage_aware_update": int(wrapper.coverage_aware_update),
        "coverage_ratio": float(coverage_ratio),
        "effective_lr": float(effective_lr),
        "effective_steps": int(effective_steps),
        "affine_update_mode": wrapper.affine_update_mode,
        "entropy_updated": int(entropy_updated),
        "skipped_reason": skipped_reason,
        "gamma_update_l2_this_batch": math.sqrt(gamma_update_sq),
        "beta_update_l2_this_batch": math.sqrt(beta_update_sq),
        "ema_mean_update_l2_this_batch": math.sqrt(ema_mean_update_sq),
        "ema_var_update_l2_this_batch": math.sqrt(ema_var_update_sq),
        **wrapper.affine_change(),
        **pred_info,
        "predicted_max_class_ratio": float(pred_info["pred_max_class_ratio"]),
        "predicted_num_classes": int(pred_info["pred_num_present_classes"]),
    }
    for class_index in range(wrapper.num_classes):
        diagnostic[f"memory_size_class_{class_index}"] = int(memory_sizes[class_index])
        diagnostic[f"soft_memory_size_class_{class_index}"] = int(soft_memory_sizes[class_index])
        diagnostic[f"replay_class_{class_index}_count"] = int(replay_counts[class_index])
    wrapper._last_eval_pseudo = eval_class_logits.detach().argmax(dim=1).cpu()
    wrapper.add_diagnostic(diagnostic)
    return eval_logits.detach()


def find_bns(model):
    replace_mods = []
    queue = [(model, "")]
    while queue:
        parent, prefix = queue.pop(0)
        for child_name, child in parent.named_children():
            if isinstance(child, nn.BatchNorm1d):
                replace_mods.append((parent, child_name, child))
            else:
                module_name = f"{prefix}.{child_name}" if prefix else child_name
                queue.append((child, module_name))
    return replace_mods


def configure_model(model, args):
    """Wrap BN layers and enable only the selected affine parameters."""
    mode = str(getattr(args, "affine_update_mode", "gamma_only"))
    if mode not in AFFINE_UPDATE_MODES:
        raise ValueError(f"Unknown affine_update_mode: {mode}")
    model.train()
    model.requires_grad_(False)
    source_weight = float(getattr(args, "ema_tent_source_weight", 0.2))
    ema_weight = float(getattr(args, "ema_tent_ema_weight", 0.5))
    batch_weight = float(getattr(args, "ema_tent_batch_weight", 0.3))
    momentum = float(getattr(args, "ema_momentum", 0.8))
    for parent, name, child in find_bns(model):
        setattr(parent, name, MIDynamicEMABatchNorm1d(child, source_weight, ema_weight, batch_weight, momentum))
    for module in model.modules():
        if isinstance(module, MIDynamicEMABatchNorm1d):
            module.layer.weight.requires_grad_(mode in {"gamma_only", "gamma_beta"})
            module.layer.bias.requires_grad_(mode in {"beta_only", "gamma_beta"})
    if getattr(args, "disable_dropout", True):
        set_dropout_eval(model)
    return model


def collect_params(model):
    """Return only selected, trainable BN affine parameters."""
    params = []
    names = []
    for module_name, module in model.named_modules():
        if not isinstance(module, MIDynamicEMABatchNorm1d):
            continue
        if module.layer.weight.requires_grad:
            params.append(module.layer.weight)
            names.append(f"{module_name}.layer.weight")
        if module.layer.bias.requires_grad:
            params.append(module.layer.bias)
            names.append(f"{module_name}.layer.bias")
    return params, names
