import unittest
from copy import deepcopy
from types import SimpleNamespace

import torch

from models.cnn1d import StressCNN1D
from TTA.adapt_algorithm import physioreg_dynamix_bn


def make_args(safe_entropy=False):
    return SimpleNamespace(
        num_classes=3,
        label_mode="3class",
        disable_dropout=True,
        ema_tent_source_weight=0.2,
        ema_tent_ema_weight=0.5,
        ema_tent_batch_weight=0.3,
        ema_momentum=0.8,
        w_batch_max=0.3,
        rho_k=128.0,
        pbar_momentum=0.9,
        stability_tau=0.05,
        min_stability_gate=0.05,
        entropy_update=safe_entropy,
        safe_entropy_update=safe_entropy,
        affine_reg_weight=0.001 if safe_entropy else 0.0,
        tent_lr=1e-4,
        tent_steps=1,
        episodic=False,
        mi_gate_eps=1e-12,
    )


def make_wrapper(state, safe_entropy=False):
    args = make_args(safe_entropy)
    model = StressCNN1D(num_classes=3, label_mode="3class")
    model.load_state_dict(state)
    model = physioreg_dynamix_bn.configure_model(model, args)
    params, _ = physioreg_dynamix_bn.collect_params(model)
    optimizer = torch.optim.Adam(params, lr=args.tent_lr) if params else None
    return physioreg_dynamix_bn.PhysioRegDynaMixBN(
        model, optimizer, steps=1, episodic=False, label_mode="3class", args=args
    )


class PhysioRegDynaMixBNTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.state = deepcopy(StressCNN1D(num_classes=3, label_mode="3class").state_dict())
        self.x = torch.randn(16, 8, 128)

    def test_statistics_only_keeps_affine_fixed(self):
        wrapper = make_wrapper(self.state, False)
        logits = wrapper(self.x)
        diagnostic = wrapper.get_diagnostics()[-1]
        self.assertEqual(tuple(logits.shape), (16, 3))
        self.assertEqual(diagnostic["gamma_l2"], 0.0)
        self.assertEqual(diagnostic["beta_l2"], 0.0)
        self.assertEqual(diagnostic["entropy_update_enabled"], 0)
        self.assertEqual(diagnostic["temporal_stability_gate"], 1.0)

    def test_safe_entropy_updates_affine_after_prediction(self):
        safe = make_wrapper(self.state, True)
        reference = make_wrapper(self.state, False)
        safe_logits = safe(self.x)
        reference_logits = reference(self.x)
        torch.testing.assert_close(safe_logits, reference_logits)
        diagnostic = safe.get_diagnostics()[-1]
        self.assertEqual(diagnostic["entropy_update_enabled"], 1)
        self.assertGreater(diagnostic["gamma_l2"] + diagnostic["beta_l2"], 0.0)

    def test_abrupt_distribution_change_is_clipped(self):
        wrapper = make_wrapper(self.state, False)
        wrapper.pbar_ema = torch.tensor([1.0, 0.0, 0.0])
        gate, js = physioreg_dynamix_bn._temporal_stability(
            torch.tensor([0.0, 1.0, 0.0]), wrapper
        )
        self.assertGreater(js, 0.0)
        self.assertEqual(gate, wrapper.min_stability_gate)

    def test_required_diagnostics_exist_for_all_classes(self):
        wrapper = make_wrapper(self.state, False)
        wrapper(self.x)
        diagnostic = wrapper.get_diagnostics()[-1]
        required = {
            "batch_index", "batch_size", "diversity_gate", "temporal_stability_gate",
            "current_gate", "ema_evidence_gate", "w_source", "w_ema", "w_batch",
            "rho", "n_eff", "js_to_pbar_ema", "entropy_update_enabled",
            "safe_entropy_update", "entropy_weight", "loss_entropy", "affine_reg_loss",
            "gamma_l2", "beta_l2", "pred_class_0_ratio", "pred_class_1_ratio",
            "pred_class_2_ratio",
        }
        self.assertFalse(required.difference(diagnostic))
        self.assertAlmostEqual(
            diagnostic["w_source"] + diagnostic["w_ema"] + diagnostic["w_batch"], 1.0
        )


if __name__ == "__main__":
    unittest.main()
