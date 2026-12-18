import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import torch
import yaml

from models.cnn1d import StressCNN1D
from TTA.adapt_algorithm import online_percentile_dynamix_bn, online_percentile_dynamix_bn_smoothed
from tests.test_online_percentile_dynamix_bn import gate_info, make_args


def make_smoothed_wrapper(state):
    args = make_args()
    model = StressCNN1D(num_classes=3, label_mode="3class")
    model.load_state_dict(state)
    model = online_percentile_dynamix_bn_smoothed.configure_model(model, args)
    return online_percentile_dynamix_bn_smoothed.OnlinePercentileDynaMixBNSmoothed(
        model, optimizer=None, steps=1, episodic=False, label_mode="3class", args=args
    )


def make_unsmoothed_wrapper(state):
    args = make_args()
    model = StressCNN1D(num_classes=3, label_mode="3class")
    model.load_state_dict(state)
    model = online_percentile_dynamix_bn.configure_model(model, args)
    return online_percentile_dynamix_bn.OnlinePercentileDynaMixBN(
        model, optimizer=None, steps=1, episodic=False, label_mode="3class", args=args
    )


class OnlinePercentileDynaMixBNSmoothedTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(41)
        self.state = deepcopy(StressCNN1D(num_classes=3, label_mode="3class").state_dict())

    def test_first_batch_uses_half_percentile_without_hyperparameter(self):
        wrapper = make_smoothed_wrapper(self.state)
        wrapper.update_temporal_stability(gate_info(0.4))
        _, _, batch_weight, _ = wrapper.compute_dynamic_weights(0.4, 64)
        self.assertAlmostEqual(wrapper.gate_percentile_raw, 0.4)
        self.assertAlmostEqual(wrapper.gate_percentile_smoothed, 0.5)
        self.assertEqual(wrapper.gate_history_len, 0)
        self.assertEqual(wrapper.gate_count_le, 0)
        self.assertAlmostEqual(wrapper.w_raw, 0.2)
        self.assertAlmostEqual(batch_weight, 0.2)

    def test_one_prior_batch_does_not_produce_zero_or_one(self):
        wrapper = make_smoothed_wrapper(self.state)
        wrapper.update_temporal_stability(gate_info(0.4))
        wrapper.update_temporal_stability(gate_info(0.2))
        self.assertEqual(wrapper.gate_percentile_raw, 0.0)
        self.assertAlmostEqual(wrapper.gate_percentile_smoothed, 1.0 / 3.0)
        wrapper.update_temporal_stability(gate_info(0.8))
        self.assertEqual(wrapper.gate_percentile_raw, 1.0)
        self.assertAlmostEqual(wrapper.gate_percentile_smoothed, 3.0 / 4.0)

    def test_unsmoothed_wrapper_keeps_existing_zero_one_behavior(self):
        wrapper = make_unsmoothed_wrapper(self.state)
        wrapper.update_temporal_stability(gate_info(0.4))
        wrapper.update_temporal_stability(gate_info(0.2))
        self.assertEqual(wrapper.gate_percentile, 0.0)
        wrapper.update_temporal_stability(gate_info(0.8))
        self.assertEqual(wrapper.gate_percentile, 1.0)

    def test_config_contains_no_forbidden_mapping_or_new_tuning_key(self):
        config = yaml.safe_load(Path("cfg/algorithm/online_percentile_dynamix_bn_smoothed.yaml").read_text())
        self.assertEqual(config["rho_k"], 128)
        self.assertEqual(config["ema_momentum"], 0.8)
        forbidden = {"ceiling", "power", "w_floor", "risk_floor", "warmup_batches", "smoothing_alpha"}
        self.assertFalse(any("high_trust" in key for key in config))
        self.assertFalse(forbidden.intersection(config))

    def test_forward_diagnostics_and_fixed_affine(self):
        wrapper = make_smoothed_wrapper(self.state)
        logits = wrapper(torch.randn(16, 8, 128))
        diagnostic = wrapper.get_diagnostics()[-1]
        required = {
            "diversity_norm", "gate_percentile_raw", "gate_percentile_smoothed",
            "gate_history_len", "gate_count_le", "w_raw", "temporal_stability",
            "confidence_stability", "risk", "w_batch_online_percentile_smoothed",
            "w_source", "w_ema", "w_batch", "rho", "n_eff", "js_to_prev_pbar",
            "js_ref_median", "current_entropy", "entropy_ref_median",
            "pred_class_0_ratio", "pred_class_1_ratio", "pred_class_2_ratio",
        }
        self.assertEqual(tuple(logits.shape), (16, 3))
        self.assertFalse(required.difference(diagnostic))
        self.assertEqual(diagnostic["gamma_l2_change"], 0.0)
        self.assertEqual(diagnostic["beta_l2_change"], 0.0)
        self.assertAlmostEqual(diagnostic["gate_percentile_smoothed"], 0.5)
        self.assertAlmostEqual(
            diagnostic["w_source"] + diagnostic["w_ema"] + diagnostic["w_batch"], 1.0
        )


if __name__ == "__main__":
    unittest.main()
