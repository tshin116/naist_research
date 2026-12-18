import unittest
from copy import deepcopy
from types import SimpleNamespace

import torch

from models.cnn1d import StressCNN1D
from TTA.adapt_algorithm import dynamix_memory_affine
from TTA.adapt_algorithm.dynamix_feature_diverse_memory_affine import kcenter_select


def make_args(mode="gamma_only", memory_enabled=True):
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
        memory_enabled=memory_enabled,
        memory_size_per_class=64,
        memory_samples_per_class=8,
        memory_batch_size=24,
        memory_min_samples=1,
        memory_balanced=True,
        memory_sample_mode="low_entropy",
        confidence_threshold=0.0,
        memory_adapt_steps=2,
        memory_tent_lr=1e-3,
        affine_update_mode=mode,
        use_entropy_loss=True,
        entropy_weight=1.0,
        use_memory_diversity_loss=True,
        diversity_weight=0.1,
        use_topology_loss=False,
        topology_weight=0.0,
        topology_margin=0.2,
        use_affine_reg=False,
        affine_reg_weight=0.0,
        online_update_mode="predict_then_adapt",
        memory_queue_mode="hard",
        soft_queue_threshold=0.25,
        soft_queue_topk=2,
        coverage_aware_update=False,
        coverage_lr_power=1.0,
        coverage_steps_mode="scale",
        min_coverage_ratio=0.34,
    )


def make_wrapper(state, mode="gamma_only", memory_enabled=True):
    args = make_args(mode, memory_enabled)
    model = StressCNN1D(num_classes=3, label_mode="3class")
    model.load_state_dict(state)
    model = dynamix_memory_affine.configure_model(model, args)
    params, _ = dynamix_memory_affine.collect_params(model)
    optimizer = torch.optim.Adam(params, lr=args.memory_tent_lr) if params else None
    return dynamix_memory_affine.DynaMixMemoryAffine(
        model, optimizer, steps=1, episodic=False, label_mode="3class", args=args
    )


class DynaMixMemoryAffineTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.state = deepcopy(StressCNN1D(num_classes=3, label_mode="3class").state_dict())
        self.x = torch.randn(12, 8, 128)

    def test_first_logits_are_pre_update(self):
        adapted = make_wrapper(self.state, "gamma_only", True)
        no_affine = make_wrapper(self.state, "none", False)
        adapted_logits = adapted(self.x)
        reference_logits = no_affine(self.x)
        torch.testing.assert_close(adapted_logits, reference_logits)
        self.assertGreater(adapted.get_diagnostics()[-1]["gamma_l2_change"], 0.0)

    def test_gamma_only_keeps_beta_fixed(self):
        wrapper = make_wrapper(self.state, "gamma_only", True)
        wrapper(self.x)
        diagnostic = wrapper.get_diagnostics()[-1]
        self.assertGreater(diagnostic["gamma_l2_change"], 0.0)
        self.assertEqual(diagnostic["beta_l2_change"], 0.0)

    def test_gamma_beta_updates_both(self):
        wrapper = make_wrapper(self.state, "gamma_beta", True)
        wrapper(self.x)
        diagnostic = wrapper.get_diagnostics()[-1]
        self.assertGreater(diagnostic["gamma_l2_change"], 0.0)
        self.assertGreater(diagnostic["beta_l2_change"], 0.0)

    def test_none_runs_without_optimizer(self):
        wrapper = make_wrapper(self.state, "none", False)
        logits = wrapper(self.x)
        self.assertEqual(tuple(logits.shape), (12, 3))
        self.assertEqual(wrapper.get_diagnostics()[-1]["skipped_reason"], "affine_disabled")

    def test_replay_does_not_duplicate_ema_update(self):
        wrapper = make_wrapper(self.state, "gamma_only", True)
        layer = wrapper.bn_layers[0]
        source_mean = layer.source_mean.detach().clone()
        source_var = layer.source_var.detach().clone()
        with torch.no_grad():
            pre_bn = wrapper.model.features[1](wrapper.model.features[0](self.x))
            batch_mean = pre_bn.mean(dim=(0, 2))
            batch_var = pre_bn.var(dim=(0, 2), unbiased=False)
        wrapper(self.x)
        alpha = 1.0 - wrapper.ema_momentum
        torch.testing.assert_close(layer.ema_mean, (1.0 - alpha) * source_mean + alpha * batch_mean)
        torch.testing.assert_close(layer.ema_var, (1.0 - alpha) * source_var + alpha * batch_var)

    def test_required_diagnostics_exist(self):
        wrapper = make_wrapper(self.state, "gamma_beta", True)
        wrapper(self.x)
        diagnostic = wrapper.get_diagnostics()[-1]
        required = {
            "batch_index", "batch_size", "gate", "w_source", "w_ema", "w_batch",
            "rho", "n_eff", "memory_total_size", "memory_size_class_0",
            "memory_size_class_1", "memory_size_class_2", "replay_batch_size",
            "replay_num_classes", "replay_class_0_count", "replay_class_1_count",
            "replay_class_2_count", "entropy_loss", "diversity_loss", "topology_loss",
            "affine_reg_loss", "total_loss", "memory_adapt_steps", "memory_tent_lr",
            "memory_warmup_batches",
            "affine_update_mode", "gamma_l2_change", "beta_l2_change",
            "gamma_relative_l2_change", "beta_relative_l2_change", "entropy_updated",
            "skipped_reason",
            "online_update_mode", "memory_queue_mode", "soft_queue_threshold",
            "soft_queue_topk", "coverage_aware_update", "coverage_ratio",
            "effective_lr", "effective_steps", "soft_memory_size_class_0",
            "soft_memory_size_class_1", "soft_memory_size_class_2",
            "predicted_max_class_ratio", "predicted_num_classes",
        }
        self.assertFalse(required.difference(diagnostic))

    def test_soft_queue_can_assign_one_sample_to_multiple_classes(self):
        memory = dynamix_memory_affine.ClasswiseOnlineMemory(num_classes=3, size_per_class=4)
        x = torch.randn(1, 8, 16)
        probs = torch.tensor([[0.50, 0.30, 0.20]])
        entropy = -(probs * probs.log()).sum(dim=1)
        added = memory.add_batch(x, probs, entropy, 0.45, "soft", 0.25, 2)
        self.assertEqual(added, 2)
        self.assertEqual(len(memory), 1)
        self.assertEqual(memory.sizes(), [1, 1, 0])
        self.assertEqual(memory.soft_sizes(), [1, 1, 0])

    def test_coverage_schedule_scales_lr_and_steps(self):
        wrapper = make_wrapper(self.state, "gamma_only", True)
        wrapper.coverage_aware_update = True
        wrapper.memory_adapt_steps = 5
        coverage, lr, steps = dynamix_memory_affine._coverage_schedule(wrapper, [8, 0, 0])
        self.assertAlmostEqual(coverage, 1.0 / 3.0)
        self.assertAlmostEqual(lr, wrapper.memory_tent_lr * wrapper.min_coverage_ratio)
        self.assertEqual(steps, 2)
        coverage, lr, steps = dynamix_memory_affine._coverage_schedule(wrapper, [8, 8, 8])
        self.assertEqual(coverage, 1.0)
        self.assertEqual(lr, wrapper.memory_tent_lr)
        self.assertEqual(steps, wrapper.memory_adapt_steps)

    def test_adapt_then_predict_stores_final_prediction(self):
        wrapper = make_wrapper(self.state, "gamma_only", True)
        wrapper.online_update_mode = "adapt_then_predict"
        logits = wrapper(self.x)
        final_pseudo = logits.argmax(dim=1).tolist()
        stored_argmax = sorted(
            entry["argmax_label"]
            for queue in wrapper.memory.queues
            for entry in queue
        )
        self.assertEqual(stored_argmax, sorted(final_pseudo))
        self.assertEqual(wrapper.get_diagnostics()[-1]["online_update_mode"], "adapt_then_predict")
        self.assertGreater(wrapper.get_diagnostics()[-1]["gamma_l2_change"], 0.0)

    def test_memory_warmup_fills_memory_without_affine_update(self):
        wrapper = make_wrapper(self.state, "gamma_only", True)
        wrapper.memory_warmup_batches = 1
        wrapper(self.x)
        first = wrapper.get_diagnostics()[-1]
        self.assertEqual(first["skipped_reason"], "memory_warmup")
        self.assertEqual(first["entropy_updated"], 0)
        self.assertEqual(first["gamma_l2_change"], 0.0)
        self.assertGreater(first["memory_total_size"], 0)
        wrapper(self.x)
        second = wrapper.get_diagnostics()[-1]
        self.assertEqual(second["entropy_updated"], 1)
        self.assertGreater(second["gamma_l2_change"], 0.0)

    def test_feature_kcenter_selects_distinct_directions(self):
        entries = [
            {"feature": torch.tensor([1.0, 0.0]), "confidence": 0.9, "entropy": 0.1},
            {"feature": torch.tensor([0.99, 0.01]), "confidence": 0.8, "entropy": 0.2},
            {"feature": torch.tensor([0.0, 1.0]), "confidence": 0.7, "entropy": 0.3},
        ]
        selected = kcenter_select(entries, 2)
        self.assertIs(selected[0], entries[0])
        self.assertIs(selected[1], entries[2])


if __name__ == "__main__":
    unittest.main()
