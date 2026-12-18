"""Transition-aware high-trust DynaMixBN without additional hyperparameters.

DynaMixHighTrustTransitionAware keeps the standard DynaMixBN current-batch
contribution but suppresses only the additional high-trust current-batch boost
when the unlabeled target stream shows an abrupt temporal change in its
prediction distribution. This uses the observation that label-free temporal
stability signals can detect affective transitions to some extent, while
avoiding the overly conservative behavior of directly multiplying the entire
current-batch BN weight by a stability gate.
"""

import math
from statistics import median

import torch

from TTA.adapt_algorithm import dynamix_high_trust_memory_affine
from TTA.adapt_algorithm.dynamix_high_trust_memory_affine import high_trust_batch_weight


class DynaMixHighTrustTransitionAware(
    dynamix_high_trust_memory_affine.DynaMixHighTrustMemoryAffine
):
    """Apply temporal stability only to the high-trust weight bonus."""

    def __init__(self, model, optimizer=None, steps=1, episodic=False, label_mode="binary", args=None):
        super().__init__(model, optimizer, steps, episodic, label_mode, args)
        self.p_bar_prev = None
        self.js_history = []
        self.temporal_stability = 1.0
        self.js_to_prev_pbar = 0.0
        self.js_ref_median = 0.0
        self.base_batch_weight = 0.0
        self.hightrust_batch_weight = 0.0
        self.hightrust_bonus = 0.0
        self.transition_aware_batch_weight = 0.0

    def reset(self):
        super().reset()
        self.p_bar_prev = None
        self.js_history = []
        self.temporal_stability = 1.0
        self.js_to_prev_pbar = 0.0
        self.js_ref_median = 0.0
        self.base_batch_weight = 0.0
        self.hightrust_batch_weight = 0.0
        self.hightrust_bonus = 0.0
        self.transition_aware_batch_weight = 0.0

    @torch.no_grad()
    def update_temporal_stability(self, gate_info):
        """Update parameter-free stability from the current causal probe p_bar."""
        p_bar = gate_info.get("p_bar")
        if p_bar is None:
            raise ValueError("Transition-aware DynaMixBN requires p_bar in gate diagnostics")
        p_bar = p_bar.detach().float().cpu().clamp_min(self.eps)
        p_bar = p_bar / p_bar.sum()

        if self.p_bar_prev is None:
            js_value = 0.0
        else:
            previous = self.p_bar_prev.clamp_min(self.eps)
            mixture = 0.5 * (p_bar + previous)
            js = 0.5 * (p_bar * (p_bar.log() - mixture.log())).sum()
            js = js + 0.5 * (previous * (previous.log() - mixture.log())).sum()
            js_value = float(js.clamp_min(0.0).item())

        if len(self.js_history) < 2:
            stability = 1.0
            js_ref = median(self.js_history) if self.js_history else 0.0
        else:
            js_ref = float(median(self.js_history))
            if js_ref <= self.eps:
                stability = 1.0
            else:
                stability = min(1.0, js_ref / (js_value + self.eps))

        self.temporal_stability = float(max(0.0, min(1.0, stability)))
        self.js_to_prev_pbar = js_value
        self.js_ref_median = float(js_ref)
        self.js_history.append(js_value)
        self.p_bar_prev = p_bar.clone()

    def compute_dynamic_weights(self, gate, batch_size):
        self.n_eff += float(batch_size) * float(gate)
        rho = 1.0 - math.exp(-self.n_eff / max(self.rho_k, 1e-12))

        base_weight = self.w_batch_max * float(gate)
        hightrust_weight = high_trust_batch_weight(
            gate,
            self.high_trust_batch_base,
            self.high_trust_batch_ceiling,
            self.high_trust_batch_power,
        )
        bonus = max(0.0, hightrust_weight - base_weight)
        batch_weight = base_weight + self.temporal_stability * bonus
        batch_weight = max(0.0, min(1.0, batch_weight))

        self.base_batch_weight = float(base_weight)
        self.hightrust_batch_weight = float(hightrust_weight)
        self.hightrust_bonus = float(bonus)
        self.transition_aware_batch_weight = float(batch_weight)

        remain = max(0.0, 1.0 - batch_weight)
        source_weight = remain * (1.0 - rho)
        ema_weight = remain * rho
        return source_weight, ema_weight, batch_weight, rho

    def add_diagnostic(self, diagnostic):
        diagnostic["temporal_stability"] = self.temporal_stability
        diagnostic["js_to_prev_pbar"] = self.js_to_prev_pbar
        diagnostic["js_ref_median"] = self.js_ref_median
        diagnostic["base_batch_weight"] = self.base_batch_weight
        diagnostic["hightrust_batch_weight"] = self.hightrust_batch_weight
        diagnostic["hightrust_bonus"] = self.hightrust_bonus
        diagnostic["transition_aware_batch_weight"] = self.transition_aware_batch_weight
        super().add_diagnostic(diagnostic)


configure_model = dynamix_high_trust_memory_affine.configure_model
collect_params = dynamix_high_trust_memory_affine.collect_params
