"""Follow-up experiments: selective BN-history updates and Conv-layer adaptation."""

from __future__ import annotations

import copy
import json
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch.func import functional_call

from selector.core import (
    EPS,
    RobustHistory,
    WindowSelector,
    clone_buffers,
    entropy_from_logits,
    extract_reference_features,
    selector_episode_starts,
)


def disable_dropout(model):
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.eval()


def current_batch_mode(model):
    model.train()
    disable_dropout(model)
    for module in model.modules():
        if isinstance(module, nn.BatchNorm1d):
            module.momentum = 0.0
    return model


def parameter_names(model, target):
    if target == "bn_affine":
        return [
            f"{name}.{suffix}"
            for name, module in model.named_modules() if isinstance(module, nn.BatchNorm1d)
            for suffix in ("weight", "bias")
        ]
    if target == "conv1":
        return ["features.0.weight"]
    if target == "conv3":
        return ["features.8.weight"]
    raise ValueError(f"Unknown update target {target}")


def freeze_to_names(model, names):
    allowed = set(names)
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in allowed)


def parameter_norms(model, names, before):
    parameters = dict(model.named_parameters())
    delta_sq, base_sq, per_name = 0.0, 0.0, {}
    for name in names:
        delta = parameters[name].detach() - before[name]
        delta_l2 = float(delta.norm().item())
        base_l2 = float(before[name].norm().item())
        per_name[name] = {"delta_l2": delta_l2, "relative_delta": delta_l2 / (base_l2 + EPS)}
        delta_sq += delta_l2**2
        base_sq += base_l2**2
    total_delta = delta_sq**0.5
    return total_delta, total_delta / (base_sq**0.5 + EPS), per_name


class SelectiveHistoryBatchNorm1d(nn.Module):
    """Source/EMA/current-stat BN whose post-prediction EMA receives selected samples only."""

    def __init__(self, layer, source_weight=0.2, ema_weight=0.5, current_weight=0.3, ema_momentum=0.8):
        super().__init__()
        self.layer = layer
        self.layer.eval()
        self.source_weight = float(source_weight)
        self.ema_weight = float(ema_weight)
        self.current_weight = float(current_weight)
        self.ema_momentum = float(ema_momentum)
        self.eps = float(layer.eps)
        self.register_buffer("source_mean", layer.running_mean.detach().clone())
        self.register_buffer("source_var", layer.running_var.detach().clone())
        self.register_buffer("ema_mean", layer.running_mean.detach().clone())
        self.register_buffer("ema_var", layer.running_var.detach().clone())
        self.last_input = None

    def forward(self, x):
        self.last_input = x.detach()
        dims = (0,) + tuple(range(2, x.ndim))
        current_mean = x.mean(dims)
        current_var = x.var(dims, unbiased=False)
        mean = self.source_weight * self.source_mean + self.ema_weight * self.ema_mean + self.current_weight * current_mean.detach()
        var = self.source_weight * self.source_var + self.ema_weight * self.ema_var + self.current_weight * current_var.detach()
        shape = [1, -1] + [1] * (x.ndim - 2)
        return (x - mean.view(*shape)) / torch.sqrt(var.view(*shape) + self.eps) * self.layer.weight.view(*shape) + self.layer.bias.view(*shape)

    @torch.no_grad()
    def update_selected_ema(self, selected):
        if self.last_input is None:
            raise RuntimeError("EMA update requested before batch forward")
        x = self.last_input.index_select(0, selected.to(self.last_input.device))
        dims = (0,) + tuple(range(2, x.ndim))
        mean, var = x.mean(dims), x.var(dims, unbiased=False)
        self.ema_mean.mul_(self.ema_momentum).add_(mean.to(self.ema_mean.device), alpha=1.0 - self.ema_momentum)
        self.ema_var.mul_(self.ema_momentum).add_(var.to(self.ema_var.device), alpha=1.0 - self.ema_momentum)

    def set_weighted_ema_from_last(self, weights):
        """Differentiable virtual EMA update for B-only G training.

        Activations are from the already completed full Support forward. Only
        the weights depend on G; Conv/BN affine/FC remain frozen.
        """
        if self.last_input is None:
            raise RuntimeError("Weighted EMA requested before Support forward")
        x = self.last_input
        sample_weight = weights.reshape([-1, 1] + [1] * (x.ndim - 2)).to(x.dtype)
        temporal_size = int(np.prod(x.shape[2:]))
        denominator = weights.sum().clamp_min(EPS) * temporal_size
        mean = (x * sample_weight).sum(dim=(0,) + tuple(range(2, x.ndim))) / denominator
        var = ((x - mean.view([1, -1] + [1] * (x.ndim - 2))).pow(2) * sample_weight).sum(
            dim=(0,) + tuple(range(2, x.ndim))
        ) / denominator
        # Assignment keeps the graph from query CE to selector weights.
        self.ema_mean = self.ema_momentum * self.ema_mean + (1.0 - self.ema_momentum) * mean
        self.ema_var = self.ema_momentum * self.ema_var + (1.0 - self.ema_momentum) * var


def replace_bn_with_selective_mixing(model, source_weight, ema_weight, current_weight, ema_momentum):
    targets = [
        (parent, name, child)
        for parent in model.modules()
        for name, child in list(parent.named_children())
        if isinstance(child, nn.BatchNorm1d)
    ]
    for parent, name, child in targets:
        setattr(parent, name, SelectiveHistoryBatchNorm1d(child, source_weight, ema_weight, current_weight, ema_momentum))
    disable_dropout(model)
    return model


def mixing_layers(model):
    return [module for module in model.modules() if isinstance(module, SelectiveHistoryBatchNorm1d)]


@dataclass
class FollowupResult:
    method: str
    accuracy: float
    macro_f1: float
    precision: list[float]
    recall: list[float]
    f1: list[float]
    confusion: list[list[int]]
    diagnostics: list[dict]
    trace: dict


def _metrics(method, labels, predictions, num_classes, diagnostics, trace):
    labels_set = list(range(num_classes))
    return FollowupResult(
        method=method,
        accuracy=float(accuracy_score(labels, predictions)),
        macro_f1=float(f1_score(labels, predictions, labels=labels_set, average="macro", zero_division=0)),
        precision=precision_score(labels, predictions, labels=labels_set, average=None, zero_division=0).tolist(),
        recall=recall_score(labels, predictions, labels=labels_set, average=None, zero_division=0).tolist(),
        f1=f1_score(labels, predictions, labels=labels_set, average=None, zero_division=0).tolist(),
        confusion=confusion_matrix(labels, predictions, labels=labels_set).tolist(),
        diagnostics=diagnostics,
        trace=trace,
    )


def _topk(scores, k, descending=True):
    return torch.argsort(scores, descending=descending, stable=True)[:k]


def evaluate_bn_history(method, source_model, reference_model, projector, c_data, cfg, device, selector=None):
    """Exp. 2: same prediction mixture; only post-prediction EMA sample choice differs."""
    model = replace_bn_with_selective_mixing(
        copy.deepcopy(source_model).to(device), cfg.mix_source_weight, cfg.mix_ema_weight,
        cfg.mix_current_weight, cfg.mix_ema_momentum,
    ).to(device).eval()
    history = RobustHistory(cfg.selector_history_size, cfg.selector_scale_floor)
    generator = torch.Generator(device=device).manual_seed(cfg.seed)
    x_all = torch.from_numpy(np.transpose(c_data["X"], (0, 2, 1))).float()
    y_all = torch.from_numpy(c_data["y"]).long()
    predictions, labels, diagnostics, logits_all, entropy_all, distance_all, score_all = [], [], [], [], [], [], []
    previous_true = None
    for batch_index, start in enumerate(range(0, len(x_all), cfg.batch_size)):
        x, y = x_all[start:start + cfg.batch_size].to(device), y_all[start:start + cfg.batch_size]
        logits = model(x)
        entropy = entropy_from_logits(logits)
        prediction = logits.detach().argmax(1).cpu()
        z = projector(extract_reference_features(reference_model, x)).detach()
        distance = history.distance(z)
        k = max(1, int(np.floor(cfg.online_selection_fraction * len(x))))
        if method == "mix_all":
            selected = torch.arange(len(x), device=device)
            scores = torch.zeros(len(x), device=device)
        elif method == "mix_random50":
            selected = torch.randperm(len(x), generator=generator, device=device)[:k]
            scores = torch.zeros(len(x), device=device); scores[selected] = 1.0
        elif method == "mix_zcenter50":
            scores = -distance
            selected = _topk(scores, k)
        elif method == "mix_g50":
            if selector is None:
                raise ValueError("mix_g50 requires a BN-history selector")
            scores = selector(z, entropy.detach(), distance.detach())
            selected = _topk(scores, k)
        else:
            raise ValueError(method)
        # Post-prediction only: all three layers use activations from this full-batch forward.
        for layer in mixing_layers(model):
            layer.update_selected_ema(selected)
        history_before = len(history)
        history.append(z)
        true_counts = torch.bincount(y, minlength=cfg.num_classes)
        transition = int(previous_true is not None and int(y[0]) != previous_true)
        previous_true = int(y[-1])
        diagnostics.append({
            "batch_index": batch_index, "batch_size": len(x), "selected_indices": json.dumps((selected.cpu() + start).tolist()),
            "selected_count": int(len(selected)), "history_size_before_append": history_before,
            "prediction_entropy_mean": float(entropy.mean().item()), "z_distance_mean": float(distance.mean().item()),
            "score_mean": float(scores.mean().item()), "score_std": float(scores.std(unbiased=False).item()),
            "pred_class_ratios": json.dumps((torch.bincount(prediction, minlength=cfg.num_classes).float() / len(prediction)).tolist()),
            "source_weight": cfg.mix_source_weight, "ema_weight": cfg.mix_ema_weight, "current_weight": cfg.mix_current_weight,
            "true_class_counts_posthoc": json.dumps(true_counts.tolist()), "transition_from_previous_posthoc": transition,
        })
        predictions.append(prediction.numpy()); labels.append(y.numpy()); logits_all.append(logits.detach().cpu().numpy())
        entropy_all.append(entropy.detach().cpu().numpy()); distance_all.append(distance.detach().cpu().numpy())
        score_all.append(scores.detach().cpu().numpy())
    return _metrics(method, np.concatenate(labels), np.concatenate(predictions), cfg.num_classes, diagnostics, {
        "logits": np.concatenate(logits_all), "prediction": np.concatenate(predictions),
        "entropy": np.concatenate(entropy_all), "z_distance": np.concatenate(distance_all),
        "scores": np.concatenate(score_all),
    })


def train_bn_history_selector(reference_model, projector, source_model, b_data, cfg, device):
    """Learn G that weights Support activations for a virtual EMA update before Query."""
    selector = WindowSelector(cfg.projection_dim, cfg.selector_hidden_dim, True).to(device)
    optimizer = torch.optim.Adam(selector.parameters(), lr=cfg.selector_lr)
    x = torch.from_numpy(np.transpose(b_data["X"], (0, 2, 1))).float().to(device)
    y = torch.from_numpy(b_data["y"]).long().to(device)
    starts = selector_episode_starts(len(x), cfg.selector_support_size, cfg.selector_query_size, cfg.selector_query_gap)
    if not starts:
        raise ValueError("B has too few windows for BN-history selector episodes")
    history_rows, grad_norms = [], []
    for epoch in range(cfg.selector_epochs):
        for start in starts:
            support = x[start:start + cfg.selector_support_size]
            query_start = start + cfg.selector_support_size + cfg.selector_query_gap
            query, query_y = x[query_start:query_start + cfg.selector_query_size], y[query_start:query_start + cfg.selector_query_size]
            model = replace_bn_with_selective_mixing(
                copy.deepcopy(source_model).to(device), cfg.mix_source_weight, cfg.mix_ema_weight,
                cfg.mix_current_weight, cfg.mix_ema_momentum,
            )
            model.requires_grad_(False)
            # Build the virtual target EMA exclusively from pre-Support B windows.
            # This is detached history: only the weighted Support update is differentiated
            # through G, while Query CE supplies its meta-gradient.
            if start:
                with torch.no_grad():
                    for history_start in range(0, start, cfg.batch_size):
                        history_batch = x[history_start:min(history_start + cfg.batch_size, start)]
                        model(history_batch)
                        all_indices = torch.arange(len(history_batch), device=device)
                        for layer in mixing_layers(model):
                            layer.update_selected_ema(all_indices)
            # Pre-Support z history is label-free and contains only earlier B windows.
            history = RobustHistory(cfg.selector_history_size, cfg.selector_scale_floor)
            if start:
                with torch.no_grad():
                    history.append(projector(extract_reference_features(reference_model, x[:start])))
            support_logits = model(support)
            entropy = entropy_from_logits(support_logits)
            z = projector(extract_reference_features(reference_model, support))
            distance = history.distance(z)
            weights = selector(z.detach(), entropy.detach(), distance.detach())
            for layer in mixing_layers(model):
                layer.set_weighted_ema_from_last(weights)
            query_logits = model(query)
            query_ce = F.cross_entropy(query_logits, query_y)
            balance = cfg.selector_balance_weight * (weights.mean() - 0.5).pow(2)
            meta_loss = query_ce + balance
            optimizer.zero_grad(); meta_loss.backward()
            grad_norm = sum(float(parameter.grad.detach().norm().item()) for parameter in selector.parameters() if parameter.grad is not None)
            if not np.isfinite(grad_norm) or grad_norm <= 0:
                raise RuntimeError("BN-history selector received no finite nonzero Query meta-gradient")
            grad_norms.append(grad_norm)
            optimizer.step()
            history_rows.append({
                "epoch": epoch, "episode_start": start, "meta_loss": float(meta_loss.detach().item()),
                "query_ce": float(query_ce.detach().item()), "balance_loss": float(balance.detach().item()),
                "weight_mean": float(weights.detach().mean().item()), "selector_grad_norm": grad_norm,
            })
    return selector.eval(), {
        "episodes": len(starts), "mean_selector_grad_norm": float(np.mean(grad_norms)), "loss_history": history_rows,
    }


def evaluate_current_bn_update(method, source_model, c_data, cfg, device, update_target=None, selector=None, reference_model=None, projector=None):
    """Exp. 3: common current-BN normalization with exactly one chosen update target."""
    model = current_batch_mode(copy.deepcopy(source_model).to(device))
    names = parameter_names(model, update_target) if update_target else []
    freeze_to_names(model, names)
    initial = {name: dict(model.named_parameters())[name].detach().clone() for name in names}
    history = RobustHistory(cfg.selector_history_size, cfg.selector_scale_floor)
    generator = torch.Generator(device=device).manual_seed(cfg.seed)
    x_all = torch.from_numpy(np.transpose(c_data["X"], (0, 2, 1))).float()
    y_all = torch.from_numpy(c_data["y"]).long()
    predictions, labels, diagnostics, logits_all, entropy_all, distance_all, score_all = [], [], [], [], [], [], []
    previous_true = None
    for batch_index, start in enumerate(range(0, len(x_all), cfg.batch_size)):
        x, y = x_all[start:start + cfg.batch_size].to(device), y_all[start:start + cfg.batch_size]
        logits, h = model(x, return_feature=True)
        entropy = entropy_from_logits(logits)
        prediction = logits.detach().argmax(1).cpu()
        k = max(1, int(np.floor(cfg.online_selection_fraction * len(x))))
        scores = torch.zeros(len(x), device=device)
        if method.endswith("_random50"):
            selected = torch.randperm(len(x), generator=generator, device=device)[:k]; scores[selected] = 1.0
        elif method.endswith("_g50"):
            z = projector(extract_reference_features(reference_model, x)).detach()
            distance = history.distance(z)
            scores = selector(z, entropy.detach(), distance.detach())
            selected = _topk(scores, k)
        else:
            selected = torch.arange(len(x), device=device)
            distance = torch.zeros_like(entropy)
        should_update = update_target is not None
        step_l2 = rel_step = grad_norm = 0.0
        per_parameter = {}
        if should_update:
            parameters = [dict(model.named_parameters())[name] for name in names]
            before = {name: parameter.detach().clone() for name, parameter in zip(names, parameters)}
            loss = entropy[selected].mean()
            gradients = torch.autograd.grad(loss, parameters)
            grad_norm = float(sum(gradient.detach().pow(2).sum().item() for gradient in gradients) ** 0.5)
            with torch.no_grad():
                for parameter, gradient in zip(parameters, gradients):
                    parameter.add_(gradient, alpha=-cfg.online_inner_lr)
            step_l2, rel_step, per_parameter = parameter_norms(model, names, before)
        cumulative_l2, cumulative_rel, _ = parameter_norms(model, names, initial) if names else (0.0, 0.0, {})
        if reference_model is not None and projector is not None:
            if not method.endswith("_g50"):
                z = projector(extract_reference_features(reference_model, x)).detach()
                distance = history.distance(z)
            history.append(z)
        true_counts = torch.bincount(y, minlength=cfg.num_classes)
        transition = int(previous_true is not None and int(y[0]) != previous_true)
        previous_true = int(y[-1])
        diagnostics.append({
            "batch_index": batch_index, "batch_size": len(x), "selected_indices": json.dumps((selected.cpu() + start).tolist()),
            "selected_count": int(len(selected)), "update_applied": int(should_update),
            "gradient_l2": grad_norm, "parameter_step_l2": step_l2, "relative_step_l2": rel_step,
            "parameter_cumulative_l2": cumulative_l2, "relative_cumulative_l2": cumulative_rel,
            "per_parameter": json.dumps(per_parameter), "prediction_entropy_mean": float(entropy.mean().item()),
            "pred_class_ratios": json.dumps((torch.bincount(prediction, minlength=cfg.num_classes).float() / len(prediction)).tolist()),
            "score_mean": float(scores.mean().item()), "score_std": float(scores.std(unbiased=False).item()),
            "true_class_counts_posthoc": json.dumps(true_counts.tolist()), "transition_from_previous_posthoc": transition,
        })
        predictions.append(prediction.numpy()); labels.append(y.numpy()); logits_all.append(logits.detach().cpu().numpy())
        entropy_all.append(entropy.detach().cpu().numpy()); distance_all.append(distance.detach().cpu().numpy()); score_all.append(scores.detach().cpu().numpy())
    return _metrics(method, np.concatenate(labels), np.concatenate(predictions), cfg.num_classes, diagnostics, {
        "logits": np.concatenate(logits_all), "prediction": np.concatenate(predictions), "entropy": np.concatenate(entropy_all),
        "z_distance": np.concatenate(distance_all), "scores": np.concatenate(score_all),
    })


def query_ce_delta(source_model, b_data, cfg, device, update_target):
    """B-only label-scored diagnostic: post-update CE minus pre-update CE on later non-overlap Q."""
    x = torch.from_numpy(np.transpose(b_data["X"], (0, 2, 1))).float().to(device)
    y = torch.from_numpy(b_data["y"]).long().to(device)
    deltas, movement = [], []
    for start in selector_episode_starts(len(x), cfg.selector_support_size, cfg.selector_query_size, cfg.selector_query_gap):
        support = x[start:start + cfg.selector_support_size]
        query_start = start + cfg.selector_support_size + cfg.selector_query_gap
        query, query_y = x[query_start:query_start + cfg.selector_query_size], y[query_start:query_start + cfg.selector_query_size]
        model = current_batch_mode(copy.deepcopy(source_model).to(device))
        names = parameter_names(model, update_target); freeze_to_names(model, names)
        with torch.no_grad():
            before_ce = float(F.cross_entropy(model(query), query_y).item())
        logits = model(support); loss = entropy_from_logits(logits).mean()
        params = [dict(model.named_parameters())[name] for name in names]
        before = {name: param.detach().clone() for name, param in zip(names, params)}
        gradients = torch.autograd.grad(loss, params)
        with torch.no_grad():
            for param, grad in zip(params, gradients):
                param.add_(grad, alpha=-cfg.online_inner_lr)
            after_ce = float(F.cross_entropy(model(query), query_y).item())
        step_l2, relative, _ = parameter_norms(model, names, before)
        deltas.append(after_ce - before_ce); movement.append((step_l2, relative))
    return {
        "episodes": len(deltas), "mean_query_ce_delta": float(np.mean(deltas)), "query_ce_deltas": deltas,
        "mean_step_l2": float(np.mean([value[0] for value in movement])),
        "mean_relative_step_l2": float(np.mean([value[1] for value in movement])),
    }


def train_selector_for_target(reference_model, projector, source_model, b_data, cfg, device, update_target):
    """B-only meta-selector for a preselected Conv target; labels appear only in later Q CE."""
    selector = WindowSelector(cfg.projection_dim, cfg.selector_hidden_dim, True).to(device)
    optimizer = torch.optim.Adam(selector.parameters(), lr=cfg.selector_lr)
    x = torch.from_numpy(np.transpose(b_data["X"], (0, 2, 1))).float().to(device)
    y = torch.from_numpy(b_data["y"]).long().to(device)
    starts = selector_episode_starts(len(x), cfg.selector_support_size, cfg.selector_query_size, cfg.selector_query_gap)
    history_out = []
    for epoch in range(cfg.selector_epochs):
        for start in starts:
            support = x[start:start + cfg.selector_support_size]
            q_start = start + cfg.selector_support_size + cfg.selector_query_gap
            query, query_y = x[q_start:q_start + cfg.selector_query_size], y[q_start:q_start + cfg.selector_query_size]
            model = current_batch_mode(copy.deepcopy(source_model).to(device))
            names = parameter_names(model, update_target); freeze_to_names(model, names)
            parameters, buffers = dict(model.named_parameters()), clone_buffers(model)
            history = RobustHistory(cfg.selector_history_size, cfg.selector_scale_floor)
            if start:
                with torch.no_grad():
                    history.append(projector(extract_reference_features(reference_model, x[:start])))
            support_logits = functional_call(model, (parameters, buffers), (support,))
            entropy = entropy_from_logits(support_logits)
            z = projector(extract_reference_features(reference_model, support))
            distance = history.distance(z)
            weights = selector(z.detach(), entropy.detach(), distance.detach())
            loss = (weights * entropy).sum() / (weights.sum() + EPS)
            grads = torch.autograd.grad(loss, [parameters[name] for name in names], create_graph=True)
            updated = dict(parameters)
            for name, grad in zip(names, grads):
                updated[name] = parameters[name] - cfg.selector_inner_lr * grad
            query_logits = functional_call(model, (updated, buffers), (query,))
            query_ce = F.cross_entropy(query_logits, query_y)
            balance = cfg.selector_balance_weight * (weights.mean() - 0.5).pow(2)
            meta_loss = query_ce + balance
            optimizer.zero_grad(); meta_loss.backward(); optimizer.step()
            history_out.append({"epoch": epoch, "episode_start": start, "meta_loss": float(meta_loss.detach().item()), "query_ce": float(query_ce.detach().item())})
    return selector.eval(), history_out
