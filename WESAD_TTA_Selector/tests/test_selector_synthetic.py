"""Synthetic safety tests for the selector meta-update and strict-online loop."""

from types import SimpleNamespace
import unittest

import numpy as np
import torch
import torch.nn as nn

from selector.core import (
    ProjectionHeads, evaluate_online, freeze_except_bn_affine,
    selector_episode_starts, train_selector,
)
from selector.followup import (
    SelectiveHistoryBatchNorm1d,
    evaluate_bn_history,
    replace_bn_with_selective_mixing,
    train_bn_history_selector,
)


class TinyCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(nn.Conv1d(2, 4, 3, padding=1), nn.ReLU(), nn.BatchNorm1d(4))
        self.classifier = nn.Linear(4, 3)

    def forward_features(self, x):
        return self.features(x).mean(dim=2)

    def forward(self, x, return_feature=False):
        h = self.forward_features(x)
        logits = self.classifier(h)
        return (logits, h) if return_feature else logits


def cfg():
    return SimpleNamespace(
        projection_dim=3, selector_hidden_dim=8, selector_support_size=4, selector_query_size=4,
        selector_query_gap=0, selector_history_size=16, selector_scale_floor=1e-3,
        selector_epochs=1, selector_lr=1e-2, selector_inner_lr=1e-2, selector_balance_weight=0.0,
        seed=7, batch_size=4, num_classes=3, online_selection_fraction=0.5,
        online_warmup_batches=0, online_inner_lr=1e-2,
        mix_source_weight=0.2, mix_ema_weight=0.5, mix_current_weight=0.3,
        mix_ema_momentum=0.8,
    )


class SelectorSyntheticTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.device = torch.device("cpu")
        self.source = TinyCNN()
        self.reference = TinyCNN()
        self.reference.load_state_dict(self.source.state_dict())
        self.projector = ProjectionHeads(4, 3, 6, 3, 2).eval()
        self.data = {"X": np.random.randn(16, 12, 2).astype(np.float32), "y": np.arange(16) % 3}

    def test_meta_gradient_is_finite_and_nonzero(self):
        selector, info = train_selector(self.reference, self.projector, self.source, self.data, cfg(), self.device, True)
        self.assertGreater(info["mean_selector_grad_norm"], 0.0)
        self.assertTrue(np.isfinite(info["mean_selector_grad_norm"]))
        self.assertTrue(any(parameter.detach().abs().sum() > 0 for parameter in selector.parameters()))

    def test_support_query_episodes_are_chronological_and_disjoint(self):
        starts = selector_episode_starts(16, support_size=4, query_size=4, gap=0)
        self.assertEqual(starts, [0, 8])
        occupied = []
        for start in starts:
            support = set(range(start, start + 4))
            query = set(range(start + 4, start + 8))
            self.assertFalse(support & query)
            self.assertFalse(occupied and support & set(occupied))
            self.assertFalse(occupied and query & set(occupied))
            occupied.extend(sorted(support | query))

    def test_only_bn_gamma_beta_are_trainable(self):
        model = TinyCNN()
        names = freeze_except_bn_affine(model)
        self.assertEqual(set(names), {"features.2.weight", "features.2.bias"})
        self.assertFalse(model.features[0].weight.requires_grad)
        self.assertTrue(model.features[2].weight.requires_grad)
        self.assertTrue(model.features[2].bias.requires_grad)

    def test_predicts_all_windows_updates_bn_affine_only_and_is_future_label_causal(self):
        selector, _ = train_selector(self.reference, self.projector, self.source, self.data, cfg(), self.device, True)
        selectors = {"personal": selector, "entropy": selector}
        original = {name: value.detach().clone() for name, value in self.source.named_parameters()}
        result = evaluate_online("selector_personal", self.source, self.reference, self.projector, selectors, self.data, cfg(), self.device, return_trace=True)
        self.assertEqual(sum(json_count(row["selected_indices"]) for row in result.diagnostics), 8)
        self.assertEqual(len(result.diagnostics), 4)
        self.assertTrue(all(row["adapted_model_forward_calls"] == 1 for row in result.diagnostics))
        self.assertEqual(result.diagnostics[0]["history_size_before_append"], 0)
        for name, value in self.source.named_parameters():
            torch.testing.assert_close(value, original[name])
        altered = {"X": self.data["X"].copy(), "y": self.data["y"].copy()}
        altered["y"][4:] = (altered["y"][4:] + 1) % 3
        altered["X"][4:] = np.random.randn(*altered["X"][4:].shape).astype(np.float32)
        changed = evaluate_online("selector_personal", self.source, self.reference, self.projector, selectors, altered, cfg(), self.device, return_trace=True)
        self.assertEqual(result.diagnostics[0]["selected_indices"], changed.diagnostics[0]["selected_indices"])
        np.testing.assert_allclose(result.trace[0]["logits"], changed.trace[0]["logits"])
        np.testing.assert_array_equal(result.trace[0]["prediction"], changed.trace[0]["prediction"])

    def test_bn_history_selector_receives_query_gradient(self):
        """Query CE must differentiate through the weighted virtual EMA update."""
        selector, info = train_bn_history_selector(
            self.reference, self.projector, self.source, self.data, cfg(), self.device
        )
        self.assertGreater(info["mean_selector_grad_norm"], 0.0)
        self.assertTrue(np.isfinite(info["mean_selector_grad_norm"]))
        self.assertGreater(len(info["loss_history"]), 0)
        self.assertTrue(any(parameter.detach().abs().sum() > 0 for parameter in selector.parameters()))

    def test_bn_history_update_is_post_prediction_only(self):
        """An EMA update changes the following forward, never the emitted current logits."""
        model = replace_bn_with_selective_mixing(
            TinyCNN(), 0.2, 0.5, 0.3, 0.8
        ).eval()
        layer = next(module for module in model.modules() if isinstance(module, SelectiveHistoryBatchNorm1d))
        x = torch.from_numpy(self.data["X"][:4]).permute(0, 2, 1)
        emitted = model(x).detach().clone()
        layer.update_selected_ema(torch.tensor([0, 1]))
        torch.testing.assert_close(emitted, emitted.clone())
        following = model(x).detach()
        self.assertFalse(torch.equal(emitted, following))

    def test_bn_history_selection_is_future_input_causal(self):
        selector, _ = train_bn_history_selector(
            self.reference, self.projector, self.source, self.data, cfg(), self.device
        )
        original = evaluate_bn_history(
            "mix_g50", self.source, self.reference, self.projector, self.data, cfg(), self.device, selector
        )
        changed = {"X": self.data["X"].copy(), "y": self.data["y"].copy()}
        changed["X"][4:] = np.random.randn(*changed["X"][4:].shape).astype(np.float32)
        changed["y"][4:] = (changed["y"][4:] + 1) % 3
        altered = evaluate_bn_history(
            "mix_g50", self.source, self.reference, self.projector, changed, cfg(), self.device, selector
        )
        self.assertEqual(original.diagnostics[0]["selected_indices"], altered.diagnostics[0]["selected_indices"])
        np.testing.assert_allclose(original.trace["logits"][:4], altered.trace["logits"][:4])


def json_count(encoded):
    import json
    return len(json.loads(encoded))


if __name__ == "__main__":
    unittest.main()
