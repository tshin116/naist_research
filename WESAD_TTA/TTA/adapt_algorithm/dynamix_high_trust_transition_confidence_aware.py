"""Confidence-aware extension of transition-aware HighTrust DynaMixBN.

DynaMixHighTrustTransitionConfidenceAware extends Transition-Aware HighTrust
DynaMixBN by suppressing the additional high-trust current-batch boost only
when the unlabeled target stream shows both an abrupt temporal change and
increased prediction uncertainty. This avoids treating all affective
transitions as harmful, since confident transitions may indicate a true shift
to a new affective state where current-batch statistics are useful.
"""

import math
from statistics import median

from TTA.adapt_algorithm import dynamix_high_trust_transition_aware
from TTA.adapt_algorithm.dynamix_high_trust_memory_affine import high_trust_batch_weight


class DynaMixHighTrustTransitionConfidenceAware(
    dynamix_high_trust_transition_aware.DynaMixHighTrustTransitionAware
):
    """Suppress the HighTrust bonus only for abrupt and uncertain batches."""

    def __init__(self, model, optimizer=None, steps=1, episodic=False, label_mode="binary", args=None):
        super().__init__(model, optimizer, steps, episodic, label_mode, args)
        self.entropy_history = []
        self.confidence_stability = 1.0
        self.current_entropy = 0.0
        self.entropy_ref_median = 0.0
        self.bonus_multiplier = 1.0
        self.transition_confidence_aware_batch_weight = 0.0

    def reset(self):
        super().reset()
        self.entropy_history = []
        self.confidence_stability = 1.0
        self.current_entropy = 0.0
        self.entropy_ref_median = 0.0
        self.bonus_multiplier = 1.0
        self.transition_confidence_aware_batch_weight = 0.0

    def update_temporal_stability(self, gate_info):
        """Update temporal and confidence stability before dynamic weighting."""
        super().update_temporal_stability(gate_info)
        current_entropy = float(gate_info["sample_entropy"])
        if len(self.entropy_history) < 2:
            confidence_stability = 1.0
            entropy_ref = median(self.entropy_history) if self.entropy_history else 0.0
        else:
            entropy_ref = float(median(self.entropy_history))
            if entropy_ref <= self.eps:
                confidence_stability = 1.0
            else:
                confidence_stability = min(1.0, entropy_ref / (current_entropy + self.eps))

        self.current_entropy = current_entropy
        self.entropy_ref_median = float(entropy_ref)
        self.confidence_stability = float(max(0.0, min(1.0, confidence_stability)))
        self.entropy_history.append(current_entropy)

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
        multiplier = 1.0 - (1.0 - self.temporal_stability) * (1.0 - self.confidence_stability)
        multiplier = max(0.0, min(1.0, multiplier))
        batch_weight = base_weight + multiplier * bonus
        batch_weight = max(0.0, min(1.0, batch_weight))

        self.base_batch_weight = float(base_weight)
        self.hightrust_batch_weight = float(hightrust_weight)
        self.hightrust_bonus = float(bonus)
        self.bonus_multiplier = float(multiplier)
        self.transition_aware_batch_weight = float(batch_weight)
        self.transition_confidence_aware_batch_weight = float(batch_weight)

        remain = max(0.0, 1.0 - batch_weight)
        source_weight = remain * (1.0 - rho)
        ema_weight = remain * rho
        return source_weight, ema_weight, batch_weight, rho

    def add_diagnostic(self, diagnostic):
        diagnostic["confidence_stability"] = self.confidence_stability
        diagnostic["bonus_multiplier"] = self.bonus_multiplier
        diagnostic["current_entropy"] = self.current_entropy
        diagnostic["entropy_ref_median"] = self.entropy_ref_median
        diagnostic["transition_confidence_aware_batch_weight"] = (
            self.transition_confidence_aware_batch_weight
        )
        super().add_diagnostic(diagnostic)


configure_model = dynamix_high_trust_transition_aware.configure_model
collect_params = dynamix_high_trust_transition_aware.collect_params
