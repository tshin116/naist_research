"""Smoothed strict online label-free DynaMixBN.

OnlinePercentileDynaMixBNSmoothed is a strict online label-free variant of
DynaMixBN. It removes the label-tuned HighTrust mapping and derives the
current-batch BN weight from the diversity gate's online percentile within each
target subject's own unlabeled stream. Compared with the unsmoothed version, it
uses a parameter-free smoothed percentile rank, (count_le + 1) / (n + 2), to
avoid unstable 0/1 percentile values when only a few past batches are available.
No target labels, future batches, labeled development subjects, Optuna-derived
parameters, memory replay, entropy update, or BN affine update are used during
test-time adaptation.
"""

from statistics import median

import torch

from TTA.adapt_algorithm import online_percentile_dynamix_bn


class OnlinePercentileDynaMixBNSmoothed(
    online_percentile_dynamix_bn.OnlinePercentileDynaMixBN
):
    """Use Laplace-style smoothing for the subject-local gate percentile."""

    def __init__(self, model, optimizer=None, steps=1, episodic=False, label_mode="binary", args=None):
        super().__init__(model, optimizer, steps, episodic, label_mode, args)
        self.gate_percentile_raw = 0.0
        self.gate_percentile_smoothed = 0.5
        self.gate_history_len = 0
        self.gate_count_le = 0
        self.w_batch_online_percentile_smoothed = 0.0

    def reset(self):
        super().reset()
        self.gate_percentile_raw = 0.0
        self.gate_percentile_smoothed = 0.5
        self.gate_history_len = 0
        self.gate_count_le = 0
        self.w_batch_online_percentile_smoothed = 0.0

    @torch.no_grad()
    def update_temporal_stability(self, gate_info):
        """Update smoothed percentile and risk using strictly prior histories."""
        gate = float(max(0.0, min(1.0, gate_info["diversity_norm"])))
        n = len(self.gate_history)
        count_le = sum(previous <= gate for previous in self.gate_history)
        raw_percentile = gate if n == 0 else count_le / n
        smoothed_percentile = 0.5 if n == 0 else (count_le + 1.0) / (n + 2.0)

        p_bar = gate_info.get("p_bar")
        if p_bar is None:
            raise ValueError("Smoothed online-percentile DynaMixBN requires p_bar diagnostics")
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

        self.gate_percentile_raw = float(max(0.0, min(1.0, raw_percentile)))
        self.gate_percentile_smoothed = float(max(0.0, min(1.0, smoothed_percentile)))
        self.gate_percentile = self.gate_percentile_smoothed
        self.gate_history_len = int(n)
        self.gate_count_le = int(count_le)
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
        source_weight, ema_weight, batch_weight, rho = super().compute_dynamic_weights(gate, batch_size)
        self.w_batch_online_percentile_smoothed = float(batch_weight)
        return source_weight, ema_weight, batch_weight, rho

    def add_diagnostic(self, diagnostic):
        diagnostic.update(
            {
                "gate_percentile_raw": self.gate_percentile_raw,
                "gate_percentile_smoothed": self.gate_percentile_smoothed,
                "gate_history_len": self.gate_history_len,
                "gate_count_le": self.gate_count_le,
                "w_batch_online_percentile_smoothed": self.w_batch_online_percentile_smoothed,
            }
        )
        super().add_diagnostic(diagnostic)


configure_model = online_percentile_dynamix_bn.configure_model
collect_params = online_percentile_dynamix_bn.collect_params
