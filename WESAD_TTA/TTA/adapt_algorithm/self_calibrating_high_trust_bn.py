"""Label-free online self-calibration for Optuna-derived HighTrust DynaMixBN.

SelfCalibratingHighTrustBN keeps the Optuna-derived HighTrust DynaMixBN mapping
from diversity gate to current-batch BN weight, but modulates it online using
only unlabeled statistics from the target subject's past stream. The method
reduces current-batch reliance only when the prediction distribution changes
abruptly and prediction uncertainty also increases, while preserving confident
transitions that may correspond to true affective state changes. No target
labels, future batches, or additional optimization are used during TTA.
"""

import math
from statistics import median

import torch

from TTA.adapt_algorithm import dynamix_high_trust_memory_affine


class SelfCalibratingHighTrustBN(
    dynamix_high_trust_memory_affine.DynaMixHighTrustMemoryAffine
):
    """Modulate the raw Optuna HighTrust weight with causal unlabeled risk."""

    def __init__(self, model, optimizer=None, steps=1, episodic=False, label_mode="binary", args=None):
        super().__init__(model, optimizer, steps, episodic, label_mode, args)
        self.p_bar_prev = None
        self.js_history = []
        self.entropy_history = []
        self.temporal_stability = 1.0
        self.confidence_stability = 1.0
        self.risk = 0.0
        self.js_to_prev_pbar = 0.0
        self.js_ref_median = 0.0
        self.current_entropy = 0.0
        self.entropy_ref_median = 0.0
        self.w_hightrust_raw = 0.0
        self.w_batch_self_calibrated = 0.0

    def reset(self):
        super().reset()
        self.p_bar_prev = None
        self.js_history = []
        self.entropy_history = []
        self.temporal_stability = 1.0
        self.confidence_stability = 1.0
        self.risk = 0.0
        self.js_to_prev_pbar = 0.0
        self.js_ref_median = 0.0
        self.current_entropy = 0.0
        self.entropy_ref_median = 0.0
        self.w_hightrust_raw = 0.0
        self.w_batch_self_calibrated = 0.0

    @torch.no_grad()
    def update_temporal_stability(self, gate_info):
        """Update stability using the current probe and only prior references."""
        p_bar = gate_info.get("p_bar")
        if p_bar is None:
            raise ValueError("Self-calibrating HighTrust BN requires p_bar diagnostics")
        p_bar = p_bar.detach().float().cpu().clamp_min(self.eps)
        p_bar = p_bar / p_bar.sum()

        if self.p_bar_prev is None:
            js_value = 0.0
        else:
            previous = self.p_bar_prev.clamp_min(self.eps)
            mixture = 0.5 * (p_bar + previous)
            js = 0.5 * (p_bar * (p_bar.log() - mixture.log())).sum()
            js += 0.5 * (previous * (previous.log() - mixture.log())).sum()
            js_value = float(js.clamp_min(0.0).item())

        if len(self.js_history) < 2:
            temporal_stability = 1.0
            js_ref = median(self.js_history) if self.js_history else 0.0
        else:
            js_ref = float(median(self.js_history))
            temporal_stability = (
                1.0 if js_ref <= self.eps else min(1.0, js_ref / (js_value + self.eps))
            )

        current_entropy = float(gate_info["sample_entropy"])
        if len(self.entropy_history) < 2:
            confidence_stability = 1.0
            entropy_ref = median(self.entropy_history) if self.entropy_history else 0.0
        else:
            entropy_ref = float(median(self.entropy_history))
            confidence_stability = (
                1.0
                if entropy_ref <= self.eps
                else min(1.0, entropy_ref / (current_entropy + self.eps))
            )

        self.temporal_stability = float(max(0.0, min(1.0, temporal_stability)))
        self.confidence_stability = float(max(0.0, min(1.0, confidence_stability)))
        self.risk = float(
            (1.0 - self.temporal_stability) * (1.0 - self.confidence_stability)
        )
        self.js_to_prev_pbar = js_value
        self.js_ref_median = float(js_ref)
        self.current_entropy = current_entropy
        self.entropy_ref_median = float(entropy_ref)

        self.js_history.append(js_value)
        self.entropy_history.append(current_entropy)
        self.p_bar_prev = p_bar.clone()

    def compute_dynamic_weights(self, gate, batch_size):
        gate = float(max(0.0, min(1.0, gate)))
        self.n_eff += float(batch_size) * gate
        rho = 1.0 - math.exp(-self.n_eff / max(self.rho_k, 1e-12))

        # Intentionally ignore high_trust_batch_base: no 0.3*g floor is used.
        raw_weight = self.high_trust_batch_ceiling * gate**self.high_trust_batch_power
        batch_weight = (1.0 - self.risk) * raw_weight
        batch_weight = max(0.0, min(1.0, batch_weight))
        self.w_hightrust_raw = float(raw_weight)
        self.w_batch_self_calibrated = float(batch_weight)

        remain = max(0.0, 1.0 - batch_weight)
        source_weight = remain * (1.0 - rho)
        ema_weight = remain * rho
        return source_weight, ema_weight, batch_weight, rho

    def add_diagnostic(self, diagnostic):
        diagnostic.update(
            {
                "temporal_stability": self.temporal_stability,
                "confidence_stability": self.confidence_stability,
                "risk": self.risk,
                "js_to_prev_pbar": self.js_to_prev_pbar,
                "js_ref_median": self.js_ref_median,
                "current_entropy": self.current_entropy,
                "entropy_ref_median": self.entropy_ref_median,
                "w_hightrust_raw": self.w_hightrust_raw,
                "w_batch_self_calibrated": self.w_batch_self_calibrated,
            }
        )
        super().add_diagnostic(diagnostic)


configure_model = dynamix_high_trust_memory_affine.configure_model
collect_params = dynamix_high_trust_memory_affine.collect_params
