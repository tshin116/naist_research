"""Fixed-current-weight BN mixing ablation for Online Percentile BN Mixing.

This is a diagnostic ablation, not a proposed adaptation method. It can use a
fixed current-batch BN weight with either the historical gate-free source-to-EMA
evidence schedule or the dynamic method's gate-preserved evidence schedule.
The latter isolates the direct current-statistics weight path while retaining
the source-to-EMA transition rule.
"""

import math

from TTA.adapt_algorithm import online_percentile_dynamix_bn_smoothed


class OnlineFixedWeightBNMixing(
    online_percentile_dynamix_bn_smoothed.OnlinePercentileDynaMixBNSmoothed
):
    """Use a fixed current BN-statistics weight instead of the diversity gate."""

    def __init__(self, model, optimizer=None, steps=1, episodic=False, label_mode="binary", args=None):
        super().__init__(model, optimizer, steps, episodic, label_mode, args)
        self.fixed_batch_weight = float(getattr(args, "fixed_batch_weight", 0.13))
        self.fixed_batch_weight = max(0.0, min(1.0, self.fixed_batch_weight))
        self.fixed_ema_evidence_mode = str(
            getattr(args, "fixed_ema_evidence_mode", "batch_count")
        ).lower()
        if self.fixed_ema_evidence_mode not in {"batch_count", "dynamic_gate"}:
            raise ValueError(
                "fixed_ema_evidence_mode must be 'batch_count' or 'dynamic_gate'"
            )
        self.fixed_source_weight = getattr(args, "fixed_source_weight", None)
        self.fixed_ema_weight = getattr(args, "fixed_ema_weight", None)
        if self.fixed_source_weight is not None and self.fixed_ema_weight is not None:
            self.fixed_source_weight = float(self.fixed_source_weight)
            self.fixed_ema_weight = float(self.fixed_ema_weight)
            total = self.fixed_source_weight + self.fixed_ema_weight + self.fixed_batch_weight
            if total <= 0.0:
                raise ValueError("Fixed BN mixing weights must have positive sum")
            self.fixed_source_weight /= total
            self.fixed_ema_weight /= total
            self.fixed_batch_weight /= total
        self.w_batch_fixed = 0.0

    def reset(self):
        super().reset()
        self.w_batch_fixed = 0.0

    def compute_dynamic_weights(self, gate, batch_size):
        if self.fixed_source_weight is not None and self.fixed_ema_weight is not None:
            # Strict fixed-ratio diagnostic: source/EMA/current ratios are constant.
            self.n_eff += float(batch_size)
            rho = self.fixed_ema_weight / max(
                self.fixed_source_weight + self.fixed_ema_weight,
                1e-12,
            )
            batch_weight = self.fixed_batch_weight
            self.w_raw = float(batch_weight)
            self.w_batch_online_percentile = float(batch_weight)
            self.w_batch_online_percentile_smoothed = float(batch_weight)
            self.w_batch_fixed = float(batch_weight)
            return self.fixed_source_weight, self.fixed_ema_weight, batch_weight, rho

        # The new sweep preserves the dynamic gate only for source-to-EMA
        # evidence, while freezing the direct current-statistics weight.
        evidence_gate = gate if self.fixed_ema_evidence_mode == "dynamic_gate" else 1.0
        self.n_eff += float(batch_size) * float(evidence_gate)
        rho = 1.0 - math.exp(-self.n_eff / max(self.rho_k, 1e-12))

        batch_weight = self.fixed_batch_weight
        remain = max(0.0, 1.0 - batch_weight)
        source_weight = remain * (1.0 - rho)
        ema_weight = remain * rho

        self.w_raw = float(batch_weight)
        self.w_batch_online_percentile = float(batch_weight)
        self.w_batch_online_percentile_smoothed = float(batch_weight)
        self.w_batch_fixed = float(batch_weight)
        return source_weight, ema_weight, batch_weight, rho

    def add_diagnostic(self, diagnostic):
        diagnostic.update(
            {
                "fixed_batch_weight": self.fixed_batch_weight,
                "fixed_source_weight": self.fixed_source_weight,
                "fixed_ema_weight": self.fixed_ema_weight,
                "w_batch_fixed": self.w_batch_fixed,
                "gate_removed": True,
                "fixed_ema_evidence_mode": self.fixed_ema_evidence_mode,
            }
        )
        super().add_diagnostic(diagnostic)


configure_model = online_percentile_dynamix_bn_smoothed.configure_model
collect_params = online_percentile_dynamix_bn_smoothed.collect_params
