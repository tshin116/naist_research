"""Strict-online window selection for BN-affine entropy adaptation."""

from __future__ import annotations

import copy
import json
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from torch.func import functional_call


EPS = 1e-8


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    probs = torch.softmax(logits, dim=1).clamp_min(EPS)
    return -(probs * probs.log()).sum(dim=1)


def configure_current_batch_bn(model: nn.Module) -> nn.Module:
    """Use current-batch BN without mutating running buffers or dropout state."""
    model.train()
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.eval()
        elif isinstance(module, nn.BatchNorm1d):
            module.momentum = 0.0
    return model


def bn_affine_names(model: nn.Module) -> list[str]:
    names = []
    for name, module in model.named_modules():
        if isinstance(module, nn.BatchNorm1d):
            names.extend([f"{name}.weight", f"{name}.bias"])
    return names


def freeze_except_bn_affine(model: nn.Module) -> list[str]:
    allowed = set(bn_affine_names(model))
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in allowed)
    return sorted(allowed)


def clone_buffers(model: nn.Module) -> dict[str, torch.Tensor]:
    return {name: value.detach().clone() for name, value in model.named_buffers()}


def functional_logits(model, parameters, buffers, x):
    return functional_call(model, (parameters, buffers), (x,))


class ProjectionHeads(nn.Module):
    """Project h to z and classify A-subject identity separately per state."""

    def __init__(self, input_dim: int, projection_dim: int, hidden_dim: int, num_states: int, num_subjects: int):
        super().__init__()
        self.projector = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, projection_dim)
        )
        self.subject_heads = nn.ModuleList([nn.Linear(projection_dim, num_subjects) for _ in range(num_states)])

    def forward(self, h):
        return self.projector(h)

    def state_subject_logits(self, z, state):
        return self.subject_heads[int(state)](z)


class WindowSelector(nn.Module):
    """Small selector G with optional removal of person-difference inputs."""

    def __init__(self, z_dim: int, hidden_dim: int, use_personal_features: bool = True):
        super().__init__()
        self.z_dim = int(z_dim)
        self.use_personal_features = bool(use_personal_features)
        self.network = nn.Sequential(
            nn.Linear(self.z_dim + 2, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 1)
        )

    def forward(self, z, entropy, distance):
        if not self.use_personal_features:
            z = torch.zeros_like(z)
            distance = torch.zeros_like(distance)
        features = torch.cat([z, entropy.reshape(-1, 1), distance.reshape(-1, 1)], dim=1)
        return torch.sigmoid(self.network(features).squeeze(1))


class RobustHistory:
    """Prior-only fixed-size z/h history with median-MAD centrality."""

    def __init__(self, max_size: int, scale_floor: float):
        self.values = deque(maxlen=int(max_size))
        self.scale_floor = float(scale_floor)

    def distance(self, values: torch.Tensor) -> torch.Tensor:
        if not self.values:
            return torch.zeros(values.size(0), device=values.device, dtype=values.dtype)
        # The bounded history is small (at most 256 x z_dim). Keep order-statistic
        # reductions on CPU because CUDA median-with-indices is nondeterministic.
        history = torch.stack(list(self.values)).to(dtype=values.dtype, device="cpu")
        median = history.median(dim=0).values
        mad = (history - median).abs().median(dim=0).values.clamp_min(self.scale_floor)
        median, mad = median.to(values.device), mad.to(values.device)
        return ((values - median).abs() / mad).mean(dim=1)

    def append(self, values: torch.Tensor):
        for value in values.detach().cpu():
            self.values.append(value.clone())

    def __len__(self):
        return len(self.values)


def extract_reference_features(reference_model, x):
    reference_model.eval()
    with torch.no_grad():
        return reference_model.forward_features(x).detach()


def train_projector(reference_model, subject_data, train_subjects, cfg, device):
    """Train P on A only and return P plus temporal-holdout diagnostics."""
    reference_model.eval()
    for parameter in reference_model.parameters():
        parameter.requires_grad_(False)
    subject_to_index = {subject: index for index, subject in enumerate(train_subjects)}
    records = []
    for subject in train_subjects:
        x = torch.from_numpy(np.transpose(subject_data[subject]["X"], (0, 2, 1))).float()
        y = torch.from_numpy(subject_data[subject]["y"]).long()
        split = max(1, int(round(len(x) * (1.0 - cfg.projector_holdout_ratio))))
        for partition, indices in (("train", slice(0, split)), ("holdout", slice(split, None))):
            if len(x[indices]) == 0:
                continue
            records.append((partition, subject_to_index[subject], x[indices], y[indices]))

    # E0 is frozen: extract all A features once, then train/diagnose P from the cache.
    all_x = torch.cat([record[2] for record in records]).to(device)
    with torch.no_grad():
        all_h = extract_reference_features(reference_model, all_x).cpu()
    cached_records, cursor = [], 0
    for partition, subject_index, x, y in records:
        next_cursor = cursor + len(x)
        cached_records.append((partition, subject_index, all_h[cursor:next_cursor], y))
        cursor = next_cursor
    feature_dim = int(all_h.shape[1])
    projector = ProjectionHeads(
        feature_dim, cfg.projection_dim, cfg.projector_hidden_dim, cfg.num_classes, len(train_subjects)
    ).to(device)
    optimizer = torch.optim.Adam(projector.parameters(), lr=cfg.projector_lr)
    train_x = torch.cat([item[2] for item in cached_records if item[0] == "train"])
    train_y = torch.cat([item[3] for item in cached_records if item[0] == "train"])
    train_subject = torch.cat([
        torch.full((len(item[2]),), item[1], dtype=torch.long) for item in cached_records if item[0] == "train"
    ])

    # State-specific inverse subject frequencies prevent a dominant subject/state from winning P.
    weights = []
    for state in range(cfg.num_classes):
        counts = torch.bincount(train_subject[train_y == state], minlength=len(train_subjects)).float()
        weights.append((counts.sum() / counts.clamp_min(1.0)) / max(len(train_subjects), 1))
    generator = torch.Generator().manual_seed(cfg.seed)
    for _ in range(cfg.projector_epochs):
        order = torch.randperm(len(train_x), generator=generator)
        for start in range(0, len(order), cfg.projector_batch_size):
            index = order[start : start + cfg.projector_batch_size]
            x_batch, y_batch, subject_batch = train_x[index].to(device), train_y[index].to(device), train_subject[index].to(device)
            z = projector(x_batch)
            losses = []
            for state in range(cfg.num_classes):
                mask = y_batch == state
                if mask.any():
                    losses.append(F.cross_entropy(projector.state_subject_logits(z[mask], state), subject_batch[mask], weight=weights[state].to(device)))
            if losses:
                optimizer.zero_grad()
                torch.stack(losses).mean().backward()
                optimizer.step()

    diagnostics = projector_diagnostics(projector, cached_records, cfg, device)
    return projector.eval(), subject_to_index, diagnostics


def projector_diagnostics(projector, records, cfg, device):
    rows = []
    z_train, y_train, z_test, y_test = [], [], [], []
    with torch.no_grad():
        for partition, subject_index, h, y in records:
            z = projector(h.to(device)).cpu()
            correct = {state: [0, 0] for state in range(cfg.num_classes)}
            for state in range(cfg.num_classes):
                mask = y == state
                if mask.any():
                    prediction = projector.state_subject_logits(z[mask].to(device), state).argmax(1).cpu()
                    correct[state] = [int((prediction == subject_index).sum()), int(mask.sum())]
            for state, (num_correct, total) in correct.items():
                if total:
                    rows.append({"partition": partition, "state": state, "subject_id_accuracy": num_correct / total, "n": total})
            (z_train if partition == "train" else z_test).append(z)
            (y_train if partition == "train" else y_test).append(y)
    # Linear state probe measures residual state information in z.
    probe = nn.Linear(cfg.projection_dim, cfg.num_classes).to(device)
    optimizer = torch.optim.Adam(probe.parameters(), lr=1e-2)
    z_tr, y_tr = torch.cat(z_train).to(device), torch.cat(y_train).to(device)
    for _ in range(100):
        optimizer.zero_grad(); loss = F.cross_entropy(probe(z_tr), y_tr); loss.backward(); optimizer.step()
    with torch.no_grad():
        accuracy = (probe(torch.cat(z_test).to(device)).argmax(1).cpu() == torch.cat(y_test)).float().mean().item()
    return {"state_subject_rows": rows, "z_state_probe_holdout_accuracy": accuracy}


def _selector_inputs(reference_model, projector, selector, x, history, device):
    h = extract_reference_features(reference_model, x)
    z = projector(h)
    # H is detached only at G input. The caller can retain its non-detached entropy for psi gradients.
    distance = history.distance(z)
    return h, z, distance


def selector_episode_starts(length: int, support_size: int, query_size: int, gap: int) -> list[int]:
    """Chronological, disjoint support/query episode starts for B-only meta-training."""
    span = support_size + gap + query_size
    return list(range(0, length - span + 1, span))


def train_selector(reference_model, projector, source_model, b_data, cfg, device, use_personal_features=True):
    """Train G on B using chronological, non-overlapping support/query episodes."""
    selector = WindowSelector(cfg.projection_dim, cfg.selector_hidden_dim, use_personal_features).to(device)
    optimizer = torch.optim.Adam(selector.parameters(), lr=cfg.selector_lr)
    x = torch.from_numpy(np.transpose(b_data["X"], (0, 2, 1))).float().to(device)
    y = torch.from_numpy(b_data["y"]).long().to(device)
    support_size, query_size, gap = cfg.selector_support_size, cfg.selector_query_size, cfg.selector_query_gap
    episode_starts = selector_episode_starts(len(x), support_size, query_size, gap)
    if not episode_starts:
        raise ValueError("B has too few windows for one non-overlapping support/query episode")
    all_grad_norms, loss_history = [], []
    for epoch in range(cfg.selector_epochs):
        for start in episode_starts:
            support = x[start : start + support_size]
            query_start = start + support_size + gap
            query, query_y = x[query_start : query_start + query_size], y[query_start : query_start + query_size]
            model = copy.deepcopy(source_model).to(device)
            configure_current_batch_bn(model)
            affine_names = freeze_except_bn_affine(model)
            parameters = dict(model.named_parameters())
            buffers = clone_buffers(model)
            with torch.no_grad():
                prior_end = start
                prior_h = extract_reference_features(reference_model, x[:prior_end]) if prior_end else None
                history = RobustHistory(cfg.selector_history_size, cfg.selector_scale_floor)
                if prior_h is not None:
                    history.append(projector(prior_h))
            support_logits = functional_logits(model, parameters, buffers, support)
            support_entropy = entropy_from_logits(support_logits)
            _, z, distance = _selector_inputs(reference_model, projector, selector, support, history, device)
            weights = selector(z.detach(), support_entropy.detach(), distance.detach())
            support_loss = (weights * support_entropy).sum() / (weights.sum() + EPS)
            affine = [parameters[name] for name in affine_names]
            gradients = torch.autograd.grad(support_loss, affine, create_graph=True, allow_unused=False)
            updated = dict(parameters)
            for name, gradient in zip(affine_names, gradients):
                updated[name] = parameters[name] - cfg.selector_inner_lr * gradient
            query_logits = functional_logits(model, updated, buffers, query)
            query_ce = F.cross_entropy(query_logits, query_y)
            balance_loss = cfg.selector_balance_weight * (weights.mean() - 0.5).pow(2)
            meta_loss = query_ce + balance_loss
            optimizer.zero_grad(); meta_loss.backward()
            grad_norm = sum(float(parameter.grad.detach().norm().item()) for parameter in selector.parameters() if parameter.grad is not None)
            if not np.isfinite(grad_norm) or grad_norm <= 0:
                raise RuntimeError("Selector received no finite nonzero meta-gradient")
            all_grad_norms.append(grad_norm)
            loss_history.append({
                "epoch": epoch, "episode_start": start,
                "meta_loss": float(meta_loss.detach().item()), "query_ce": float(query_ce.detach().item()),
                "balance_loss": float(balance_loss.detach().item()),
                "weight_mean": float(weights.detach().mean().item()), "selector_grad_norm": grad_norm,
            })
            optimizer.step()
    return selector.eval(), {
        "episodes": len(episode_starts), "mean_selector_grad_norm": float(np.mean(all_grad_norms)),
        "loss_history": loss_history,
    }


@dataclass
class OnlineResult:
    method: str
    accuracy: float
    macro_f1: float
    precisions: list[float]
    recalls: list[float]
    f1s: list[float]
    confusion: list[list[int]]
    diagnostics: list[dict]
    trace: list[dict] | None = None


def _rank_indices(scores, k, descending=True):
    # stable=True makes index order the specified deterministic tie-break.
    return torch.argsort(scores, descending=descending, stable=True)[:k]


def _affine_step_l2(model: nn.Module, before: dict[str, torch.Tensor], affine_names: list[str]):
    """Return one update's aggregate BN gamma/beta L2 changes."""
    gamma_sq, beta_sq = 0.0, 0.0
    parameters = dict(model.named_parameters())
    for name in affine_names:
        delta_sq = float((parameters[name].detach() - before[name]).pow(2).sum().item())
        if name.endswith(".weight"):
            gamma_sq += delta_sq
        else:
            beta_sq += delta_sq
    return float(gamma_sq ** 0.5), float(beta_sq ** 0.5)


def _affine_layer_l2(model: nn.Module, reference: dict[str, torch.Tensor], affine_names: list[str]):
    """Per-BN-layer gamma/beta L2 deviations relative to a parameter snapshot."""
    current = dict(model.named_parameters())
    values: dict[str, dict[str, float]] = {}
    for name in affine_names:
        layer, kind = name.rsplit(".", 1)
        values.setdefault(layer, {})["gamma" if kind == "weight" else "beta"] = float(
            (current[name].detach() - reference[name]).pow(2).sum().sqrt().item()
        )
    return values


def evaluate_online(method, source_model, reference_model, projector, selector, c_data, cfg, device, return_trace=False):
    """Predict-then-adapt C. Labels are read only after pre-update logits are stored."""
    model = copy.deepcopy(source_model).to(device)
    if method == "source":
        model.eval()
        affine_names = []
    else:
        configure_current_batch_bn(model)
        affine_names = freeze_except_bn_affine(model)
    initial_affine = {name: value.detach().clone() for name, value in model.named_parameters() if name in affine_names}
    history_z = RobustHistory(cfg.selector_history_size, cfg.selector_scale_floor)
    history_h = RobustHistory(cfg.selector_history_size, cfg.selector_scale_floor)
    generator = torch.Generator(device=device).manual_seed(cfg.seed)
    x_all = torch.from_numpy(np.transpose(c_data["X"], (0, 2, 1))).float()
    y_all = torch.from_numpy(c_data["y"]).long()
    all_prediction, all_labels, diagnostics, trace = [], [], [], []
    previous_true_label = None
    for batch_index, start in enumerate(range(0, len(x_all), cfg.batch_size)):
        x = x_all[start : start + cfg.batch_size].to(device)
        y = y_all[start : start + cfg.batch_size]
        # This is the only forward of the adapted model for this arrival batch.
        # Selection masks its per-window entropy; it never triggers a selected-only forward.
        adapted_model_forward_calls = 1
        logits, h = model(x, return_feature=True)
        entropy = entropy_from_logits(logits)
        prediction = logits.detach().argmax(1).cpu()
        h_ref = extract_reference_features(reference_model, x)
        z = projector(h_ref).detach()
        d_z, d_h = history_z.distance(z), history_h.distance(h.detach())
        k = max(1, int(np.floor(cfg.online_selection_fraction * len(x))))
        scores = torch.zeros(len(x), device=device)
        selected = torch.arange(len(x), device=device)
        if method == "source":
            # Source predictions should use source BN stats, handled below on a dedicated model.
            pass
        elif method == "random":
            selected = torch.randperm(len(x), generator=generator, device=device)[:k]
            scores[selected] = 1.0
        elif method == "low_entropy":
            scores = -entropy.detach(); selected = _rank_indices(scores, k)
        elif method == "h_iqr":
            scores = -d_h; selected = _rank_indices(scores, k)
        elif method == "z_center":
            scores = -d_z; selected = _rank_indices(scores, k)
        elif method in {"selector_entropy", "selector_personal", "selector_continuous"}:
            active_selector = selector["entropy"] if method == "selector_entropy" else selector["personal"]
            scores = active_selector(z, entropy.detach(), d_z.detach())
            selected = _rank_indices(scores, k)
        elif method in {"norm", "full"}:
            selected = torch.arange(len(x), device=device)
        else:
            raise ValueError(f"Unknown method: {method}")

        should_update = method not in {"source", "norm"} and batch_index >= cfg.online_warmup_batches
        gamma_delta_l2, beta_delta_l2, step_layer_l2 = 0.0, 0.0, {}
        if should_update:
            if method == "selector_continuous":
                weights = scores / scores.sum().clamp_min(EPS)
                loss = (weights * entropy).sum()
            else:
                loss = entropy[selected].mean()
            parameters = [dict(model.named_parameters())[name] for name in affine_names]
            before = {name: parameter.detach().clone() for name, parameter in zip(affine_names, parameters)}
            gradients = torch.autograd.grad(loss, parameters, allow_unused=False)
            with torch.no_grad():
                for parameter, gradient in zip(parameters, gradients):
                    parameter.add_(gradient, alpha=-cfg.online_inner_lr)
            gamma_delta_l2, beta_delta_l2 = _affine_step_l2(model, before, affine_names)
            step_layer_l2 = _affine_layer_l2(model, before, affine_names)

        history_size_before_append = len(history_z)
        history_z.append(z)
        history_h.append(h.detach())
        all_prediction.append(prediction.numpy()); all_labels.append(y.numpy())
        class_ratio = torch.bincount(prediction, minlength=cfg.num_classes).float() / max(len(prediction), 1)
        # y is used after logits and selections are finalized, for post-hoc stream analysis only.
        true_counts = torch.bincount(y, minlength=cfg.num_classes)
        transition_from_previous = int(previous_true_label is not None and int(y[0]) != previous_true_label)
        previous_true_label = int(y[-1])
        cumulative_layer_l2 = _affine_layer_l2(model, initial_affine, affine_names)
        diagnostics.append({
            "batch_index": batch_index, "stream_start": start, "batch_size": len(x), "selected_count": int(len(selected)),
            "selected_indices": json.dumps((selected.detach().cpu() + start).tolist()),
            "scores": json.dumps([float(value) for value in scores.detach().cpu()]),
            "pred_class_ratios": json.dumps([float(value) for value in class_ratio]),
            "true_class_counts_posthoc": json.dumps([int(value) for value in true_counts]),
            "true_num_classes_posthoc": int((true_counts > 0).sum()),
            "transition_from_previous_posthoc": transition_from_previous,
            "history_size_before_append": history_size_before_append, "update_applied": int(should_update),
            "gamma_step_l2": gamma_delta_l2, "beta_step_l2": beta_delta_l2,
            "score_min": float(scores.detach().min().item()), "score_max": float(scores.detach().max().item()),
            "score_std": float(scores.detach().std(unbiased=False).item()),
            "score_mean": float(scores.detach().mean().item()),
            "prediction_entropy_mean": float(entropy.detach().mean().item()),
            "z_distance_mean": float(d_z.detach().mean().item()),
            "z_distance_std": float(d_z.detach().std(unbiased=False).item()),
            "adapted_model_forward_calls": adapted_model_forward_calls,
            "gamma_layer_step_l2": json.dumps({key: value.get("gamma", 0.0) for key, value in step_layer_l2.items()}),
            "beta_layer_step_l2": json.dumps({key: value.get("beta", 0.0) for key, value in step_layer_l2.items()}),
            "gamma_layer_cumulative_l2": json.dumps({key: value.get("gamma", 0.0) for key, value in cumulative_layer_l2.items()}),
            "beta_layer_cumulative_l2": json.dumps({key: value.get("beta", 0.0) for key, value in cumulative_layer_l2.items()}),
        })
        if return_trace:
            trace.append({
                "batch_index": batch_index,
                "stream_start": start,
                "logits": logits.detach().cpu().numpy(),
                "prediction": prediction.numpy(),
                "selected_indices": (selected.detach().cpu() + start).numpy(),
                "scores": scores.detach().cpu().numpy(),
                "entropy": entropy.detach().cpu().numpy(),
                "z_distance": d_z.detach().cpu().numpy(),
                "gamma_step_l2": gamma_delta_l2,
                "beta_step_l2": beta_delta_l2,
                "adapted_model_forward_calls": adapted_model_forward_calls,
            })

    labels, predictions = np.concatenate(all_labels), np.concatenate(all_prediction)
    class_labels = list(range(cfg.num_classes))
    precision = precision_score(labels, predictions, labels=class_labels, average=None, zero_division=0).tolist()
    recalls = recall_score(labels, predictions, labels=class_labels, average=None, zero_division=0).tolist()
    class_f1 = f1_score(labels, predictions, labels=class_labels, average=None, zero_division=0).tolist()
    macro = float(f1_score(labels, predictions, labels=class_labels, average="macro", zero_division=0))
    return OnlineResult(
        method, float(accuracy_score(labels, predictions)), macro, precision, recalls, class_f1,
        confusion_matrix(labels, predictions, labels=class_labels).tolist(), diagnostics, trace if return_trace else None,
    )
