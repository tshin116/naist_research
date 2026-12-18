import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from models.cnn1d import StressCNN1D
from TTA.adapt_algorithm import online_percentile_dynamix_bn


def make_args():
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
        rho_k=128.0,
        ema_momentum=0.8,
        ema_tent_source_weight=0.2,
        ema_tent_ema_weight=0.5,
        ema_tent_batch_weight=0.3,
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
    model = online_percentile_dynamix_bn.configure_model(model, args)
    return online_percentile_dynamix_bn.OnlinePercentileDynaMixBN(
        model, optimizer=None, steps=1, episodic=False, label_mode="3class", args=args
    )


def gate_info(gate, p_bar=None, entropy=0.2):
    return {
        "diversity_norm": gate,
        "p_bar": p_bar if p_bar is not None else torch.tensor([0.8, 0.1, 0.1]),
        "sample_entropy": entropy,
    }


class OnlinePercentileDynaMixBNTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(37)
        self.state = deepcopy(StressCNN1D(num_classes=3, label_mode="3class").state_dict())

    def test_first_batch_uses_gate_as_percentile(self):
        wrapper = make_wrapper(self.state)
        wrapper.update_temporal_stability(gate_info(0.4))
        _, _, batch_weight, _ = wrapper.compute_dynamic_weights(0.4, 64)
        self.assertEqual(wrapper.gate_history, [0.4])
        self.assertAlmostEqual(wrapper.gate_percentile, 0.4)
        self.assertAlmostEqual(wrapper.w_raw, 0.16)
        self.assertAlmostEqual(batch_weight, 0.16)

    def test_percentile_uses_only_past_gates(self):
        wrapper = make_wrapper(self.state)
        wrapper.update_temporal_stability(gate_info(0.4))
        wrapper.update_temporal_stability(gate_info(0.2))
        self.assertEqual(wrapper.gate_percentile, 0.0)
        wrapper.update_temporal_stability(gate_info(0.4))
        self.assertEqual(wrapper.gate_percentile, 1.0)
        self.assertEqual(wrapper.gate_history, [0.4, 0.2, 0.4])

    def test_risk_scales_raw_weight_without_floor(self):
        wrapper = make_wrapper(self.state)
        wrapper.gate_percentile = 0.75
        wrapper.risk = 0.6
        _, _, batch_weight, _ = wrapper.compute_dynamic_weights(0.8, 64)
        self.assertAlmostEqual(wrapper.w_raw, 0.6)
        self.assertAlmostEqual(batch_weight, 0.24)

    def test_config_contains_no_hightrust_mapping(self):
        path = Path("cfg/algorithm/online_percentile_dynamix_bn.yaml")
        config = yaml.safe_load(path.read_text())
        self.assertEqual(config["rho_k"], 128)
        self.assertEqual(config["ema_momentum"], 0.8)
        self.assertFalse(any("high_trust" in key for key in config))
        self.assertFalse(any(key in config for key in ("ceiling", "power", "w_floor", "risk_floor")))

    def test_forward_diagnostics_and_fixed_affine(self):
        wrapper = make_wrapper(self.state)
        logits = wrapper(torch.randn(16, 8, 128))
        diagnostic = wrapper.get_diagnostics()[-1]
        required = {
            "diversity_norm", "gate_percentile", "w_raw", "temporal_stability",
            "confidence_stability", "risk", "w_batch_online_percentile",
            "w_source", "w_ema", "w_batch", "rho", "n_eff",
            "js_to_prev_pbar", "js_ref_median", "current_entropy",
            "entropy_ref_median", "pred_class_0_ratio", "pred_class_1_ratio",
            "pred_class_2_ratio",
        }
        self.assertEqual(tuple(logits.shape), (16, 3))
        self.assertFalse(required.difference(diagnostic))
        self.assertEqual(diagnostic["gamma_l2_change"], 0.0)
        self.assertEqual(diagnostic["beta_l2_change"], 0.0)
        self.assertAlmostEqual(
            diagnostic["w_source"] + diagnostic["w_ema"] + diagnostic["w_batch"], 1.0
        )


if __name__ == "__main__":
    unittest.main()
