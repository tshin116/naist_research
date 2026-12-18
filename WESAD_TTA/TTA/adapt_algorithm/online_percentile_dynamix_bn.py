"""Strict online label-free DynaMixBN with subject-local gate percentiles.

OnlinePercentileDynaMixBN removes the label-tuned HighTrust mapping and derives
the current-batch BN weight from the diversity gate's online percentile within
each target subject's own unlabeled stream. Combined with a risk signal based
on temporal prediction change and prediction uncertainty, the method uses no
target labels, future batches, or labeled development subjects for test-time
control.
"""

import math
from statistics import median

import torch

from TTA.adapt_algorithm import dynamix_memory_affine


class OnlinePercentileDynaMixBN(dynamix_memory_affine.DynaMixMemoryAffine):
    """Mix BN statistics using a causal percentile of the diversity gate."""

    def __init__(self, model, optimizer=None, steps=1, episodic=False, label_mode="binary", args=None):
        super().__init__(model, optimizer, steps, episodic, label_mode, args)
        self.gate_history = []
        self.p_bar_prev = None
        self.js_history = []
        self.entropy_history = []
        self.gate_percentile = 0.0
        self.w_raw = 0.0
        self.temporal_stability = 1.0
        self.confidence_stability = 1.0
        self.risk = 0.0
        self.w_batch_online_percentile = 0.0
        self.js_to_prev_pbar = 0.0
        self.js_ref_median = 0.0
        self.current_entropy = 0.0
        self.entropy_ref_median = 0.0

    def reset(self):
        super().reset()
        self.gate_history = []
        self.p_bar_prev = None
        self.js_history = []
        self.entropy_history = []
        self.gate_percentile = 0.0
        self.w_raw = 0.0
        self.temporal_stability = 1.0
        self.confidence_stability = 1.0
        self.risk = 0.0
        self.w_batch_online_percentile = 0.0
        self.js_to_prev_pbar = 0.0
        self.js_ref_median = 0.0
        self.current_entropy = 0.0
        self.entropy_ref_median = 0.0

    @torch.no_grad()
    def update_temporal_stability(self, gate_info):
        """Update percentile and stability against strictly prior histories."""
        gate = float(max(0.0, min(1.0, gate_info["diversity_norm"])))
        if self.gate_history:
            percentile = sum(previous <= gate for previous in self.gate_history) / len(
                self.gate_history
            )
        else:
            percentile = gate

        p_bar = gate_info.get("p_bar")
        if p_bar is None:
            raise ValueError("Online-percentile DynaMixBN requires p_bar diagnostics")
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

        self.gate_percentile = float(max(0.0, min(1.0, percentile)))
        self.temporal_stability = float(max(0.0, min(1.0, temporal_stability)))
        self.confidence_stability = float(max(0.0, min(1.0, confidence_stability)))
        self.risk = float(
            (1.0 - self.temporal_stability) * (1.0 - self.confidence_stability)
        )
        self.js_to_prev_pbar = js_value
        self.js_ref_median = float(js_ref)
        self.current_entropy = current_entropy
        self.entropy_ref_median = float(entropy_ref)

        self.gate_history.append(gate)
        self.js_history.append(js_value)
        self.entropy_history.append(current_entropy)
        self.p_bar_prev = p_bar.clone()

    def compute_dynamic_weights(self, gate, batch_size):
        gate = float(max(0.0, min(1.0, gate)))
        self.n_eff += float(batch_size) * gate
        rho = 1.0 - math.exp(-self.n_eff / max(self.rho_k, 1e-12))

        raw_weight = gate * self.gate_percentile
        batch_weight = (1.0 - self.risk) * raw_weight
        batch_weight = max(0.0, min(1.0, batch_weight))
        self.w_raw = float(raw_weight)
        self.w_batch_online_percentile = float(batch_weight)

        remain = max(0.0, 1.0 - batch_weight)
        source_weight = remain * (1.0 - rho)
        ema_weight = remain * rho
        return source_weight, ema_weight, batch_weight, rho

    def add_diagnostic(self, diagnostic):
        diagnostic.update(
            {
                "gate_percentile": self.gate_percentile,
                "w_raw": self.w_raw,
                "temporal_stability": self.temporal_stability,
                "confidence_stability": self.confidence_stability,
                "risk": self.risk,
                "w_batch_online_percentile": self.w_batch_online_percentile,
                "js_to_prev_pbar": self.js_to_prev_pbar,
                "js_ref_median": self.js_ref_median,
                "current_entropy": self.current_entropy,
                "entropy_ref_median": self.entropy_ref_median,
            }
        )
        super().add_diagnostic(diagnostic)


configure_model = dynamix_memory_affine.configure_model
collect_params = dynamix_memory_affine.collect_params
