"""Minimal probes for current-batch vs balanced-memory BN affine adaptation.

MinimalBalancedMemoryAffineProbe is not intended as a new TTA method optimized
for accuracy. It is an analysis probe for testing whether the class composition
of the adaptation batch drives BN affine adaptation under block-structured
wearable affect streams.

The probe compares current-batch entropy adaptation with class-balanced replay
adaptation under the same DynaMixBN statistics, same learning rate, same
one-step gamma-and-beta update, and same entropy loss. The only intended
difference is the composition of the adaptation batch: the current batch versus
a balanced replay batch constructed from past unlabeled samples.
"""

from collections import deque
import math

import torch
import torch.nn as nn

from TTA.adapt_algorithm.common import (
    forward_with_features,
    logits_to_class_logits,
    set_dropout_eval,
    softmax_entropy,
)
from TTA.adapt_algorithm.mi_dynamic_ema_tent import estimate_batch_gate, prediction_distribution
from TTA.adapt_algorithm import online_percentile_dynamix_bn_smoothed


class MinimalClasswiseFIFO:
    """Class-wise FIFO memory with capacity derived from the current batch size."""

    def __init__(self, num_classes):
        self.num_classes = int(num_classes)
        self.queues = [deque() for _ in range(self.num_classes)]
        self.sequence = 0
        self.capacity_per_class = 0

    def clear(self):
        for queue in self.queues:
            queue.clear()
        self.sequence = 0
        self.capacity_per_class = 0

    def _set_capacity(self, batch_size):
        self.capacity_per_class = int(batch_size)
        for queue in self.queues:
            while len(queue) > self.capacity_per_class:
                queue.popleft()

    def add_batch(self, x, pseudo, entropy):
        self._set_capacity(x.size(0))
        x_cpu = x.detach().cpu()
        pseudo_cpu = pseudo.detach().cpu().long()
        entropy_cpu = entropy.detach().cpu()
        for sample_index, (sample, label, ent) in enumerate(zip(x_cpu, pseudo_cpu, entropy_cpu)):
            class_index = int(label.item())
            entry = {
                "x": sample.clone(),
                "pseudo_label": class_index,
                "entropy": float(ent.item()),
                "sequence": self.sequence + sample_index,
            }
            self.queues[class_index].append(entry)
            while len(self.queues[class_index]) > self.capacity_per_class:
                self.queues[class_index].popleft()
        self.sequence += int(x.size(0))
        return int(x.size(0))

    def sizes(self):
        return [len(queue) for queue in self.queues]

    def total_size(self):
        return sum(self.sizes())

    def replay(self, batch_size):
        available = [index for index, queue in enumerate(self.queues) if queue]
        if not available:
            return []
        selected = []
        offsets = {index: 0 for index in available}
        while len(selected) < int(batch_size):
            progressed = False
            for class_index in available:
                queue = self.queues[class_index]
                offset = offsets[class_index]
                if offset < len(queue):
                    selected.append(queue[-1 - offset])
                    offsets[class_index] += 1
                    progressed = True
                    if len(selected) >= int(batch_size):
                        break
            if not progressed:
                break
        return selected


class MinimalCurrentAffineProbe(online_percentile_dynamix_bn_smoothed.OnlinePercentileDynaMixBNSmoothed):
    """Control probe: update BN affine parameters from the current batch only."""

    probe_name = "minimal_current_affine_probe"

    def __init__(self, model, optimizer=None, steps=1, episodic=False, label_mode="binary", args=None):
        super().__init__(model, optimizer, steps, episodic, label_mode, args)
        self.memory = MinimalClasswiseFIFO(self.num_classes)
        self.probe_update_steps = int(getattr(args, "probe_update_steps", 1))
        if self.probe_update_steps < 1:
            raise ValueError("probe_update_steps must be positive")

    def reset(self):
        super().reset()
        self.memory = MinimalClasswiseFIFO(self.num_classes)

    def _replay_entries(self, x, pseudo, entropy):
        x_cpu = x.detach().cpu()
        pseudo_cpu = pseudo.detach().cpu().long()
        entropy_cpu = entropy.detach().cpu()
        return [
            {
                "x": sample.clone(),
                "pseudo_label": int(label.item()),
                "entropy": float(ent.item()),
                "sequence": index,
            }
            for index, (sample, label, ent) in enumerate(zip(x_cpu, pseudo_cpu, entropy_cpu))
        ]

    def _update_from_entries(self, entries, device):
        if self.optimizer is None:
            return 0.0, False, "optimizer_missing"
        if not entries:
            return 0.0, False, "empty_update_batch"
        replay_x = torch.stack([entry["x"] for entry in entries]).to(device)
        total_loss = 0.0
        for _ in range(self.probe_update_steps):
            logits, _ = forward_with_features(self.model, replay_x)
            class_logits = logits_to_class_logits(logits, self.label_mode)
            loss = softmax_entropy(class_logits).mean()
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total_loss += float(loss.detach().item())
        return total_loss / float(self.probe_update_steps), True, ""

    def _gamma_change(self):
        gamma_sq = gamma_source_sq = 0.0
        for layer, source_gamma in zip(self.bn_layers, self.source_gamma):
            gamma = layer.layer.weight.detach()
            gamma_sq += float((gamma - source_gamma.to(gamma.device)).pow(2).sum().item())
            gamma_source_sq += float(source_gamma.pow(2).sum().item())
        gamma_l2 = math.sqrt(gamma_sq)
        return gamma_l2, gamma_l2 / max(math.sqrt(gamma_source_sq), 1e-12)

    def _beta_change(self):
        beta_sq = beta_source_sq = 0.0
        for layer, source_beta in zip(self.bn_layers, self.source_beta):
            beta = layer.layer.bias.detach()
            beta_sq += float((beta - source_beta.to(beta.device)).pow(2).sum().item())
            beta_source_sq += float(source_beta.pow(2).sum().item())
        beta_l2 = math.sqrt(beta_sq)
        return beta_l2, beta_l2 / max(math.sqrt(beta_source_sq), 1e-12)

    @torch.enable_grad()
    def forward(self, x):
        if self.episodic:
            self.reset()
        self.model.train()
        if self.disable_dropout:
            set_dropout_eval(self.model)

        gate_info = estimate_batch_gate(x, self)
        gate = float(max(0.0, min(1.0, gate_info["diversity_norm"])))
        self.update_temporal_stability(gate_info)
        source_weight, ema_weight, batch_weight, rho = self.compute_dynamic_weights(gate, x.size(0))
        self.set_mixture_weights(source_weight, ema_weight, batch_weight)

        eval_logits, _ = forward_with_features(self.model, x)
        class_logits = logits_to_class_logits(eval_logits, self.label_mode)
        probs = torch.softmax(class_logits.detach(), dim=1)
        pseudo = probs.argmax(dim=1)
        entropy = -(probs * probs.clamp_min(self.eps).log()).sum(dim=1)
        alpha = 1.0 - self.ema_momentum
        self.update_ema_once(alpha)

        replay_entries = self._replay_entries(x, pseudo, entropy)
        loss_entropy, update_applied, skip_reason = self._update_from_entries(replay_entries, x.device)
        gamma_l2, gamma_rel = self._gamma_change()
        beta_l2, beta_rel = self._beta_change()
        self._add_probe_diagnostic(
            x,
            pseudo,
            replay_entries,
            loss_entropy,
            update_applied,
            skip_reason,
            source_weight,
            ema_weight,
            batch_weight,
            rho,
            gate_info,
            gamma_l2,
            gamma_rel,
            beta_l2,
            beta_rel,
        )
        self._last_eval_pseudo = pseudo.detach().cpu()
        return eval_logits.detach()

    def _add_probe_diagnostic(
        self,
        x,
        pseudo,
        replay_entries,
        loss_entropy,
        update_applied,
        skip_reason,
        source_weight,
        ema_weight,
        batch_weight,
        rho,
        gate_info,
        gamma_l2,
        gamma_rel,
        beta_l2,
        beta_rel,
    ):
        current_counts = torch.bincount(pseudo.detach().cpu(), minlength=self.num_classes).tolist()
        replay_counts = [0] * self.num_classes
        for entry in replay_entries:
            replay_counts[int(entry["pseudo_label"])] += 1
        memory_sizes = self.memory.sizes()
        diagnostic = {
            "method_name": self.probe_name,
            "batch_size": int(x.size(0)),
            "num_classes": int(self.num_classes),
            "memory_total_size": int(self.memory.total_size()),
            "memory_available_classes": int(sum(size > 0 for size in memory_sizes)),
            "replay_size": int(len(replay_entries)),
            "replay_unique_size": int(len({entry["sequence"] for entry in replay_entries})),
            "replay_available_classes": int(sum(count > 0 for count in replay_counts)),
            "loss_entropy": float(loss_entropy),
            "probe_update_steps": int(self.probe_update_steps),
            "gamma_l2_from_source": float(gamma_l2),
            "gamma_relative_l2_from_source": float(gamma_rel),
            "beta_l2_from_source": float(beta_l2),
            "beta_relative_l2_from_source": float(beta_rel),
            "update_applied": int(update_applied),
            "skip_reason": skip_reason,
            "w_source": float(source_weight),
            "w_ema": float(ema_weight),
            "w_batch": float(batch_weight),
            "rho": float(rho),
            "diversity_norm": float(gate_info["diversity_norm"]),
            "gate_percentile_smoothed": float(self.gate_percentile_smoothed),
            "temporal_stability": float(self.temporal_stability),
            "confidence_stability": float(self.confidence_stability),
            "risk": float(self.risk),
            **prediction_distribution(class_logits_from_pseudo(pseudo, self.num_classes, x.device)),
        }
        for class_index in range(self.num_classes):
            diagnostic[f"memory_class_{class_index}_size"] = int(memory_sizes[class_index])
            diagnostic[f"replay_class_{class_index}_count"] = int(replay_counts[class_index])
            diagnostic[f"current_pred_class_{class_index}_count"] = int(current_counts[class_index])
        self.add_diagnostic(diagnostic)


class MinimalBalancedMemoryAffineProbe(MinimalCurrentAffineProbe):
    """Probe: update BN gamma from a deterministic class-balanced FIFO replay."""

    probe_name = "minimal_balanced_memory_affine_probe"

    def _replay_entries(self, x, pseudo, entropy):
        self.memory.add_batch(x, pseudo, entropy)
        return self.memory.replay(x.size(0))

    @torch.enable_grad()
    def forward(self, x):
        if self.episodic:
            self.reset()
        self.model.train()
        if self.disable_dropout:
            set_dropout_eval(self.model)

        gate_info = estimate_batch_gate(x, self)
        gate = float(max(0.0, min(1.0, gate_info["diversity_norm"])))
        self.update_temporal_stability(gate_info)
        source_weight, ema_weight, batch_weight, rho = self.compute_dynamic_weights(gate, x.size(0))
        self.set_mixture_weights(source_weight, ema_weight, batch_weight)

        eval_logits, _ = forward_with_features(self.model, x)
        class_logits = logits_to_class_logits(eval_logits, self.label_mode)
        probs = torch.softmax(class_logits.detach(), dim=1)
        pseudo = probs.argmax(dim=1)
        entropy = -(probs * probs.clamp_min(self.eps).log()).sum(dim=1)
        alpha = 1.0 - self.ema_momentum
        self.update_ema_once(alpha)

        replay_entries = self._replay_entries(x, pseudo, entropy)
        loss_entropy, update_applied, skip_reason = self._update_from_entries(replay_entries, x.device)
        gamma_l2, gamma_rel = self._gamma_change()
        beta_l2, beta_rel = self._beta_change()
        self._add_probe_diagnostic(
            x,
            pseudo,
            replay_entries,
            loss_entropy,
            update_applied,
            skip_reason,
            source_weight,
            ema_weight,
            batch_weight,
            rho,
            gate_info,
            gamma_l2,
            gamma_rel,
            beta_l2,
            beta_rel,
        )
        self._last_eval_pseudo = pseudo.detach().cpu()
        return eval_logits.detach()


def class_logits_from_pseudo(pseudo, num_classes, device):
    logits = torch.zeros((pseudo.numel(), num_classes), device=device)
    logits.scatter_(1, pseudo.reshape(-1, 1).to(device), 1.0)
    return logits


def configure_model(model, args):
    args.affine_update_mode = str(getattr(args, "probe_affine_update_mode", "gamma_beta"))
    args.memory_enabled = False
    args.memory_adapt_steps = 1
    args.online_update_mode = "predict_then_adapt"
    args.use_entropy_loss = True
    args.use_memory_diversity_loss = False
    args.use_topology_loss = False
    args.use_affine_reg = False
    return online_percentile_dynamix_bn_smoothed.configure_model(model, args)


def collect_params(model):
    return online_percentile_dynamix_bn_smoothed.collect_params(model)
