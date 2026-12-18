"""Train A-only source/P, B-only G, then strictly-online evaluate target C."""

from __future__ import annotations

import argparse
import copy
import csv
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
import yaml

from data_processing import wesad
from models.cnn1d import StressCNN1D
from selector.core import (
    configure_current_batch_bn,
    evaluate_online,
    train_projector,
    train_selector,
)


ROOT = Path(__file__).resolve().parent


def load_config(path):
    with open(path, encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle) or {}
    return SimpleNamespace(**cfg)


def seed_everything(seed):
    np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    # The selector comparison is small enough that reproducibility is preferred
    # to selecting potentially nondeterministic kernels.
    torch.use_deterministic_algorithms(True, warn_only=True)


def device_for(name):
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def subject_ids(cfg):
    return wesad.discover_subjects(Path(cfg.dataset_dir).resolve())


def choose_b(subjects, target, rule):
    candidates = [subject for subject in subjects if subject != target]
    if rule == "next_subject":
        target_index = subjects.index(target)
        for offset in range(1, len(subjects)):
            candidate = subjects[(target_index + offset) % len(subjects)]
            if candidate != target:
                return candidate
    if rule == "first_available":
        return candidates[0]
    raise ValueError(f"Unsupported selector subject rule: {rule}")


def tensor_data(item, device):
    x = torch.from_numpy(np.transpose(item["X"], (0, 2, 1))).float().to(device)
    y = torch.from_numpy(item["y"]).long().to(device)
    return x, y


def limit_subject_windows(subject_data, limit):
    """Deterministic smoke-only temporal subsampling; disabled when limit is null."""
    if not limit:
        return subject_data
    limited = {}
    for subject, item in subject_data.items():
        if len(item["X"]) <= limit:
            limited[subject] = item
            continue
        index = np.linspace(0, len(item["X"]) - 1, int(limit), dtype=np.int64)
        limited[subject] = {"X": item["X"][index], "y": item["y"][index]}
    return limited


def class_weights(y, num_classes, device):
    counts = torch.bincount(y, minlength=num_classes).float()
    weights = counts.sum() / (num_classes * counts.clamp_min(1))
    return weights.to(device)


def train_source_a(subject_data, train_subjects, cfg, device):
    """Fixed-epoch source training strictly from A subjects."""
    x = torch.cat([tensor_data(subject_data[subject], device)[0] for subject in train_subjects])
    y = torch.cat([tensor_data(subject_data[subject], device)[1] for subject in train_subjects])
    model = StressCNN1D(cfg.num_channels, cfg.num_classes, cfg.label_mode).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.source_lr)
    weights = class_weights(y, cfg.num_classes, device)
    generator = torch.Generator(device=device).manual_seed(cfg.seed)
    model.train()
    for _ in range(cfg.source_epochs):
        order = torch.randperm(len(x), generator=generator, device=device)
        for start in range(0, len(order), cfg.batch_size):
            index = order[start : start + cfg.batch_size]
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x[index]), y[index], weight=weights)
            loss.backward(); optimizer.step()
    return model.eval()


def checkpoint_path(target, selector_subject, cfg):
    scope = getattr(cfg, "max_windows_per_subject", None)
    scope_tag = "full" if scope is None else f"smoke{int(scope)}"
    return ROOT / "checkpoints" / (
        f"source_A_for_C{target}_B{selector_subject}_{scope_tag}_e{int(cfg.source_epochs)}.pt"
    )


def load_or_train_source(subject_data, a_subjects, b_subject, c_subject, cfg, device, force=False):
    path = checkpoint_path(c_subject, b_subject, cfg)
    expected = {
        "A": a_subjects,
        "B": b_subject,
        "C": c_subject,
        "source_epochs": cfg.source_epochs,
        "max_windows_per_subject": getattr(cfg, "max_windows_per_subject", None),
    }
    if path.exists() and not force:
        payload = torch.load(path, map_location=device, weights_only=False)
        if payload.get("split") == expected:
            model = StressCNN1D(cfg.num_channels, cfg.num_classes, cfg.label_mode).to(device)
            model.load_state_dict(payload["model_state_dict"], strict=True)
            return model.eval(), path, False
    model = train_source_a(subject_data, a_subjects, cfg, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state_dict": model.state_dict(), "split": expected, "config": vars(cfg)}, path)
    return model, path, True


def write_json(path, value):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def _read_summary(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def run_fold(cfg, target, selector_subject=None, force_source=False, output_dir=None, resume=False):
    seed_everything(cfg.seed)
    device = device_for(cfg.device)
    subjects = subject_ids(cfg)
    if target not in subjects:
        raise ValueError(f"Unknown target subject {target}; available: {subjects}")
    b_subject = selector_subject or choose_b(subjects, target, cfg.selector_subject_rule)
    if b_subject == target:
        raise ValueError("B and C must differ")
    a_subjects = [subject for subject in subjects if subject not in {target, b_subject}]
    if len(a_subjects) != len(subjects) - 2:
        raise AssertionError("A/B/C split is not disjoint")
    if output_dir is not None:
        out_dir = Path(output_dir)
        if resume and (out_dir / "summary.csv").exists():
            return out_dir, _read_summary(out_dir / "summary.csv")
    else:
        timestamp = datetime.now().strftime("%y%m%d_%H%M%S")
        out_dir = ROOT / "logs" / f"selector_C{target}_B{b_subject}_{timestamp}"
    subject_data = limit_subject_windows(
        wesad.load_data_per_subject(cfg), getattr(cfg, "max_windows_per_subject", None)
    )
    source, source_path, source_trained = load_or_train_source(
        subject_data, a_subjects, b_subject, target, cfg, device, force_source
    )
    reference = copy.deepcopy(source).to(device).eval()
    projector, mapping, projector_info = train_projector(reference, subject_data, a_subjects, cfg, device)
    selector_personal, selector_info = train_selector(reference, projector, source, subject_data[b_subject], cfg, device, True)
    selector_entropy, entropy_info = train_selector(reference, projector, source, subject_data[b_subject], cfg, device, False)

    out_dir.mkdir(parents=True, exist_ok=True)
    source_snapshot = out_dir / "source_model.pt"
    torch.save({"model_state_dict": source.state_dict(), "split": {"A": a_subjects, "B": b_subject, "C": target}}, source_snapshot)
    write_json(out_dir / "split_and_config.json", {
        "A": a_subjects, "B": b_subject, "C": target, "source_checkpoint": str(source_path),
        "source_model_snapshot": str(source_snapshot),
        "source_trained_this_run": source_trained, "config": vars(cfg),
        "projector_subject_mapping": mapping, "projector_diagnostics": projector_info,
        "selector_personal_diagnostics": selector_info, "selector_entropy_diagnostics": entropy_info,
    })
    torch.save({"state_dict": projector.state_dict(), "A": a_subjects, "B": b_subject, "C": target}, out_dir / "projector.pt")
    torch.save({"state_dict": selector_personal.state_dict(), "A": a_subjects, "B": b_subject, "C": target}, out_dir / "selector_personal.pt")
    torch.save({"state_dict": selector_entropy.state_dict(), "A": a_subjects, "B": b_subject, "C": target}, out_dir / "selector_entropy.pt")

    methods = ["source", "norm", "full", "random", "low_entropy", "h_iqr", "z_center", "selector_entropy", "selector_personal", "selector_continuous"]
    summary = []
    selectors = {"personal": selector_personal, "entropy": selector_entropy}
    for method in methods:
        result = evaluate_online(method, source, reference, projector, selectors, subject_data[target], cfg, device, return_trace=True)
        summary.append({
            "method": method, "accuracy": result.accuracy, "macro_f1": result.macro_f1,
            **{f"precision_{i}": value for i, value in enumerate(result.precisions)},
            **{f"recall_{i}": value for i, value in enumerate(result.recalls)},
            **{f"f1_{i}": value for i, value in enumerate(result.f1s)},
        })
        write_json(out_dir / f"classification_metrics_{method}.json", {
            "accuracy": result.accuracy, "macro_f1": result.macro_f1,
            "precision": result.precisions, "recall": result.recalls, "f1": result.f1s,
            "confusion_matrix": result.confusion,
        })
        with open(out_dir / f"batch_diagnostics_{method}.csv", "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(result.diagnostics[0]))
            writer.writeheader(); writer.writerows(result.diagnostics)
        np.savez_compressed(
            out_dir / f"prediction_trace_{method}.npz",
            logits=np.concatenate([item["logits"] for item in result.trace]),
            prediction=np.concatenate([item["prediction"] for item in result.trace]),
            entropy=np.concatenate([item["entropy"] for item in result.trace]),
            z_distance=np.concatenate([item["z_distance"] for item in result.trace]),
            batch_index=np.concatenate([
                np.full(len(item["prediction"]), item["batch_index"], dtype=np.int64) for item in result.trace
            ]),
        )
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0])); writer.writeheader(); writer.writerows(summary)
    return out_dir, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "cfg/selector_wesad_3class.yaml"))
    parser.add_argument("--target-subject")
    parser.add_argument("--selector-subject")
    parser.add_argument("--all-folds", action="store_true")
    parser.add_argument("--force-source", action="store_true")
    parser.add_argument("--run-dir", help="All-fold output directory. Existing completed folds are reused.")
    cli = parser.parse_args()
    cfg = load_config(cli.config)
    subjects = subject_ids(cfg)
    targets = subjects if cli.all_folds else [cli.target_subject or subjects[0]]
    if cli.selector_subject and cli.all_folds:
        parser.error("--selector-subject is valid for one fold only")
    all_rows = []
    if cli.run_dir or cli.all_folds:
        run_dir = Path(cli.run_dir) if cli.run_dir else ROOT / "logs" / f"all_folds_{datetime.now().strftime('%y%m%d_%H%M%S')}"
        run_dir.mkdir(parents=True, exist_ok=True)
        manifest = run_dir / "experiment_config.json"
        if not manifest.exists():
            write_json(manifest, {"config": vars(cfg), "targets": targets, "seed": cfg.seed})
    else:
        run_dir = None
    for target in targets:
        b_subject = cli.selector_subject or choose_b(subjects, target, cfg.selector_subject_rule)
        output = run_dir / f"fold_C{target}_B{b_subject}" if run_dir else None
        output, rows = run_fold(cfg, target, cli.selector_subject, cli.force_source, output_dir=output, resume=bool(run_dir))
        print(f"Completed C={target}: {output}")
        all_rows.extend([{"target_subject": target, **row} for row in rows])
    if cli.all_folds:
        aggregate = run_dir / "all_folds_summary.csv"
        with open(aggregate, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(all_rows[0])); writer.writeheader(); writer.writerows(all_rows)
        print(f"All-fold rows: {aggregate}")


if __name__ == "__main__":
    main()
