import unittest
from copy import deepcopy
from types import SimpleNamespace

import torch

from models.cnn1d import StressCNN1D
from TTA.adapt_algorithm import dynamix_high_trust_transition_aware
from TTA.adapt_algorithm import dynamix_high_trust_transition_confidence_aware
from TTA.adapt_algorithm.dynamix_high_trust_memory_affine import high_trust_batch_weight


def make_args():
    return SimpleNamespace(
        num_classes=3,
        label_mode="3class",
        disable_dropout=True,
        dynamic_mixture_weights=True,
        mi_gate=True,
        gate_aware_ema=False,
        gate_threshold=0.2,
        mi_gate_power=1.0,
        mi_min_gate=0.0,
        mi_probe_batch_weight=0.0,
        mi_gate_eps=1e-12,
        w_batch_max=0.3,
        rho_k=128.0,
        ema_momentum=0.8,
        ema_tent_source_weight=0.2,
        ema_tent_ema_weight=0.5,
        ema_tent_batch_weight=0.3,
        high_trust_batch_base=0.3,
        high_trust_batch_ceiling=0.95,
        high_trust_batch_power=4.0,
        memory_enabled=False,
        memory_size_per_class=64,
        memory_samples_per_class=8,
        memory_batch_size=24,
        memory_min_samples=8,
        memory_balanced=True,
        memory_sample_mode="low_entropy",
        confidence_threshold=0.45,
        memory_adapt_steps=0,
        memory_warmup_batches=0,
        memory_tent_lr=1e-3,
        affine_update_mode="none",
        online_update_mode="predict_then_adapt",
        memory_queue_mode="hard",
        soft_queue_threshold=0.25,
        soft_queue_topk=2,
        coverage_aware_update=False,
        coverage_lr_power=1.0,
        coverage_steps_mode="scale",
        min_coverage_ratio=0.34,
        use_entropy_loss=False,
        entropy_weight=0.0,
        use_memory_diversity_loss=False,
        diversity_weight=0.0,
        use_topology_loss=False,
        topology_weight=0.0,
        topology_margin=0.2,
        use_affine_reg=False,
        affine_reg_weight=0.0,
    )


def make_wrapper(state):
    args = make_args()
    model = StressCNN1D(num_classes=3, label_mode="3class")
    model.load_state_dict(state)
    model = dynamix_high_trust_transition_aware.configure_model(model, args)
    return dynamix_high_trust_transition_aware.DynaMixHighTrustTransitionAware(
        model, optimizer=None, steps=1, episodic=False, label_mode="3class", args=args
    )


def make_confidence_wrapper(state):
    args = make_args()
    model = StressCNN1D(num_classes=3, label_mode="3class")
    model.load_state_dict(state)
    model = dynamix_high_trust_transition_confidence_aware.configure_model(model, args)
    return dynamix_high_trust_transition_confidence_aware.DynaMixHighTrustTransitionConfidenceAware(
        model, optimizer=None, steps=1, episodic=False, label_mode="3class", args=args
    )


class DynaMixHighTrustTransitionAwareTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(23)
        self.state = deepcopy(StressCNN1D(num_classes=3, label_mode="3class").state_dict())

    def test_stability_uses_previous_js_median_without_parameters(self):
        wrapper = make_wrapper(self.state)
        wrapper.update_temporal_stability({"p_bar": torch.tensor([0.9, 0.05, 0.05])})
        self.assertEqual(wrapper.temporal_stability, 1.0)
        wrapper.update_temporal_stability({"p_bar": torch.tensor([0.05, 0.9, 0.05])})
        self.assertEqual(wrapper.temporal_stability, 1.0)
        wrapper.update_temporal_stability({"p_bar": torch.tensor([0.9, 0.05, 0.05])})
        self.assertGreater(wrapper.js_ref_median, 0.0)
        self.assertGreater(wrapper.temporal_stability, 0.0)
        self.assertLess(wrapper.temporal_stability, 1.0)

    def test_stability_suppresses_only_hightrust_bonus(self):
        wrapper = make_wrapper(self.state)
        gate = 0.8
        base = wrapper.w_batch_max * gate
        hightrust = high_trust_batch_weight(
            gate,
            wrapper.high_trust_batch_base,
            wrapper.high_trust_batch_ceiling,
            wrapper.high_trust_batch_power,
        )
        wrapper.temporal_stability = 0.0
        _, _, suppressed, _ = wrapper.compute_dynamic_weights(gate, 64)
        self.assertAlmostEqual(suppressed, base)
        wrapper.temporal_stability = 1.0
        _, _, trusted, _ = wrapper.compute_dynamic_weights(gate, 64)
        self.assertAlmostEqual(trusted, hightrust)

    def test_forward_keeps_affine_fixed_and_logs_transition_terms(self):
        wrapper = make_wrapper(self.state)
        logits = wrapper(torch.randn(16, 8, 128))
        diagnostic = wrapper.get_diagnostics()[-1]
        self.assertEqual(tuple(logits.shape), (16, 3))
        self.assertEqual(diagnostic["gamma_l2_change"], 0.0)
        self.assertEqual(diagnostic["beta_l2_change"], 0.0)
        required = {
            "temporal_stability", "js_to_prev_pbar", "js_ref_median",
            "base_batch_weight", "hightrust_batch_weight", "hightrust_bonus",
            "transition_aware_batch_weight", "w_source", "w_ema", "w_batch",
            "rho", "n_eff", "effective_mi_gate", "diversity_norm",
            "sample_entropy_norm", "pred_class_0_ratio", "pred_class_1_ratio",
            "pred_class_2_ratio",
        }
        self.assertFalse(required.difference(diagnostic))
        self.assertGreaterEqual(diagnostic["w_batch"], diagnostic["base_batch_weight"])
        self.assertLessEqual(diagnostic["w_batch"], diagnostic["hightrust_batch_weight"])

    def test_confidence_aware_multiplier_requires_both_instabilities(self):
        wrapper = make_confidence_wrapper(self.state)
        wrapper.temporal_stability = 0.2
        wrapper.confidence_stability = 1.0
        wrapper.compute_dynamic_weights(0.8, 64)
        self.assertEqual(wrapper.bonus_multiplier, 1.0)

        wrapper.temporal_stability = 1.0
        wrapper.confidence_stability = 0.2
        wrapper.compute_dynamic_weights(0.8, 64)
        self.assertEqual(wrapper.bonus_multiplier, 1.0)

        wrapper.temporal_stability = 0.2
        wrapper.confidence_stability = 0.2
        wrapper.compute_dynamic_weights(0.8, 64)
        self.assertAlmostEqual(wrapper.bonus_multiplier, 0.36)
        self.assertGreater(wrapper.transition_confidence_aware_batch_weight, wrapper.base_batch_weight)
        self.assertLess(wrapper.transition_confidence_aware_batch_weight, wrapper.hightrust_batch_weight)

    def test_confidence_history_uses_past_entropy_median(self):
        wrapper = make_confidence_wrapper(self.state)
        wrapper.update_temporal_stability({"p_bar": torch.tensor([0.9, 0.05, 0.05]), "sample_entropy": 0.2})
        wrapper.update_temporal_stability({"p_bar": torch.tensor([0.05, 0.9, 0.05]), "sample_entropy": 0.2})
        wrapper.update_temporal_stability({"p_bar": torch.tensor([0.9, 0.05, 0.05]), "sample_entropy": 0.4})
        self.assertAlmostEqual(wrapper.entropy_ref_median, 0.2)
        self.assertAlmostEqual(wrapper.confidence_stability, 0.5)
        self.assertLess(wrapper.temporal_stability, 1.0)

    def test_confidence_aware_diagnostics_and_fixed_affine(self):
        wrapper = make_confidence_wrapper(self.state)
        wrapper(torch.randn(16, 8, 128))
        diagnostic = wrapper.get_diagnostics()[-1]
        required = {
            "temporal_stability", "confidence_stability", "bonus_multiplier",
            "js_to_prev_pbar", "js_ref_median", "current_entropy",
            "entropy_ref_median", "base_batch_weight", "hightrust_batch_weight",
            "hightrust_bonus", "transition_confidence_aware_batch_weight",
            "w_source", "w_ema", "w_batch", "rho", "n_eff",
            "effective_mi_gate", "diversity_norm", "sample_entropy_norm",
            "pred_class_0_ratio", "pred_class_1_ratio", "pred_class_2_ratio",
        }
        self.assertFalse(required.difference(diagnostic))
        self.assertEqual(diagnostic["gamma_l2_change"], 0.0)
        self.assertEqual(diagnostic["beta_l2_change"], 0.0)


if __name__ == "__main__":
    unittest.main()
