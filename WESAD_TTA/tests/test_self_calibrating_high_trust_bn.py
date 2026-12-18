import unittest
from copy import deepcopy
from types import SimpleNamespace

import torch

from models.cnn1d import StressCNN1D
from TTA.adapt_algorithm import self_calibrating_high_trust_bn


def make_args(base=0.0):
    return SimpleNamespace(
        num_classes=3,
        label_mode="3class",
        disable_dropout=True,
        dynamic_mixture_weights=True,
        mi_gate=False,
        gate_aware_ema=False,
        gate_threshold=0.2,
        mi_gate_power=1.0,
        mi_min_gate=0.0,
        mi_probe_batch_weight=0.0,
        mi_gate_eps=1e-12,
        w_batch_max=0.3,
        rho_k=47.31785278548845,
        ema_momentum=0.7258364499139344,
        ema_tent_source_weight=0.2,
        ema_tent_ema_weight=0.5,
        ema_tent_batch_weight=0.3,
        high_trust_batch_base=base,
        high_trust_batch_ceiling=0.6536459375078321,
        high_trust_batch_power=6.970079083459943,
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


def make_wrapper(state, base=0.0):
    args = make_args(base)
    model = StressCNN1D(num_classes=3, label_mode="3class")
    model.load_state_dict(state)
    model = self_calibrating_high_trust_bn.configure_model(model, args)
    return self_calibrating_high_trust_bn.SelfCalibratingHighTrustBN(
        model, optimizer=None, steps=1, episodic=False, label_mode="3class", args=args
    )


class SelfCalibratingHighTrustBNTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(31)
        model = StressCNN1D(num_classes=3, label_mode="3class")
        self.state = deepcopy(model.state_dict())

    def test_raw_weight_has_no_standard_dynamix_floor(self):
        wrapper = make_wrapper(self.state, base=0.3)
        gate = 0.5
        wrapper.risk = 0.0
        _, _, batch_weight, _ = wrapper.compute_dynamic_weights(gate, 64)
        expected = wrapper.high_trust_batch_ceiling * gate**wrapper.high_trust_batch_power
        self.assertAlmostEqual(batch_weight, expected)
        self.assertLess(batch_weight, wrapper.w_batch_max * gate)

    def test_risk_scales_the_complete_raw_weight_without_floor(self):
        wrapper = make_wrapper(self.state)
        wrapper.risk = 0.6
        _, _, batch_weight, _ = wrapper.compute_dynamic_weights(0.8, 64)
        self.assertAlmostEqual(batch_weight, 0.4 * wrapper.w_hightrust_raw)

    def test_risk_requires_temporal_and_confidence_instability(self):
        wrapper = make_wrapper(self.state)
        wrapper.update_temporal_stability(
            {"p_bar": torch.tensor([0.9, 0.05, 0.05]), "sample_entropy": 0.2}
        )
        wrapper.update_temporal_stability(
            {"p_bar": torch.tensor([0.05, 0.9, 0.05]), "sample_entropy": 0.2}
        )
        wrapper.update_temporal_stability(
            {"p_bar": torch.tensor([0.9, 0.05, 0.05]), "sample_entropy": 0.4}
        )
        self.assertLess(wrapper.temporal_stability, 1.0)
        self.assertAlmostEqual(wrapper.confidence_stability, 0.5)
        self.assertAlmostEqual(
            wrapper.risk,
            (1.0 - wrapper.temporal_stability) * (1.0 - wrapper.confidence_stability),
        )

    def test_forward_logs_required_diagnostics_and_keeps_affine_fixed(self):
        wrapper = make_wrapper(self.state)
        logits = wrapper(torch.randn(16, 8, 128))
        diagnostic = wrapper.get_diagnostics()[-1]
        required = {
            "diversity_norm", "sample_entropy_norm", "temporal_stability",
            "confidence_stability", "risk", "js_to_prev_pbar", "js_ref_median",
            "current_entropy", "entropy_ref_median", "w_hightrust_raw",
            "w_batch_self_calibrated", "w_source", "w_ema", "w_batch", "rho",
            "n_eff", "pred_class_0_ratio", "pred_class_1_ratio", "pred_class_2_ratio",
        }
        self.assertEqual(tuple(logits.shape), (16, 3))
        self.assertFalse(required.difference(diagnostic))
        self.assertEqual(diagnostic["gamma_l2_change"], 0.0)
        self.assertEqual(diagnostic["beta_l2_change"], 0.0)
        self.assertAlmostEqual(
            diagnostic["w_source"] + diagnostic["w_ema"] + diagnostic["w_batch"], 1.0
        )
        self.assertEqual(diagnostic["risk"], 0.0)
        self.assertAlmostEqual(diagnostic["w_batch"], diagnostic["w_hightrust_raw"])


if __name__ == "__main__":
    unittest.main()
