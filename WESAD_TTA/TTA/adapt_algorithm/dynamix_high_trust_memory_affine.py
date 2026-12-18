"""DynaMix memory adaptation with high-trust current-batch statistics.

This is intentionally separate from ``dynamix_memory_affine``. It retains the
source-to-EMA transition but allows a confident, diverse batch to contribute
nearly all BN statistics.
"""

import math

from TTA.adapt_algorithm import dynamix_memory_affine


def high_trust_batch_weight(gate, base_max=0.3, ceiling=0.95, power=4.0):
    """Return a cautious-at-low-gate, near-current-only-at-high-gate weight."""
    gate = float(max(0.0, min(1.0, gate)))
    base_max = float(base_max)
    ceiling = float(ceiling)
    power = float(power)
    if not 0.0 <= base_max <= ceiling <= 1.0:
        raise ValueError("Expected 0 <= high_trust_batch_base <= high_trust_batch_ceiling <= 1")
    if power < 1.0:
        raise ValueError("high_trust_batch_power must be at least 1")
    return base_max * gate + (ceiling - base_max) * gate**power


class DynaMixHighTrustMemoryAffine(dynamix_memory_affine.DynaMixMemoryAffine):
    """Separate high-trust DynaMixBN variant with the existing online replay."""

    def __init__(self, model, optimizer=None, steps=1, episodic=False, label_mode="binary", args=None):
        super().__init__(model, optimizer, steps, episodic, label_mode, args)
        self.high_trust_batch_base = float(getattr(args, "high_trust_batch_base", 0.3))
        self.high_trust_batch_ceiling = float(getattr(args, "high_trust_batch_ceiling", 0.95))
        self.high_trust_batch_power = float(getattr(args, "high_trust_batch_power", 4.0))
        # Validate eagerly, including configs used with no-affine adaptation.
        high_trust_batch_weight(
            0.0,
            self.high_trust_batch_base,
            self.high_trust_batch_ceiling,
            self.high_trust_batch_power,
        )

    def compute_dynamic_weights(self, gate, batch_size):
        self.n_eff += float(batch_size) * float(gate)
        rho = 1.0 - math.exp(-self.n_eff / max(self.rho_k, 1e-12))
        batch_weight = high_trust_batch_weight(
            gate,
            self.high_trust_batch_base,
            self.high_trust_batch_ceiling,
            self.high_trust_batch_power,
        )
        remain = max(0.0, 1.0 - batch_weight)
        return remain * (1.0 - rho), remain * rho, batch_weight, rho

    def add_diagnostic(self, diagnostic):
        diagnostic["high_trust_batch_base"] = self.high_trust_batch_base
        diagnostic["high_trust_batch_ceiling"] = self.high_trust_batch_ceiling
        diagnostic["high_trust_batch_power"] = self.high_trust_batch_power
        super().add_diagnostic(diagnostic)


configure_model = dynamix_memory_affine.configure_model
collect_params = dynamix_memory_affine.collect_params

