"""Run follow-up Exp. 2 selective BN-history and Exp. 3 Conv target experiments."""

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
import yaml

from data_processing import wesad
from models.cnn1d import StressCNN1D
from run_selector_experiment import device_for, seed_everything
from selector.core import ProjectionHeads, WindowSelector
from selector.followup import (
    evaluate_bn_history,
    evaluate_current_bn_update,
    query_ce_delta,
    train_bn_history_selector,
    train_selector_for_target,
)


ROOT = Path(__file__).resolve().parent


def load_yaml(path):
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def save_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def find_base_fold(base_root, target):
    matches = list(Path(base_root).glob(f"fold_C{target}_B*/split_and_config.json"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one formal base fold for {target}, found {len(matches)}")
    return matches[0].parent


def load_fold_artifacts(base_fold, cfg, device):
    metadata = json.loads((base_fold / "split_and_config.json").read_text(encoding="utf-8"))
    source_path = Path(metadata.get("source_model_snapshot", metadata["source_checkpoint"]))
    payload = torch.load(source_path, map_location=device, weights_only=False)
    source = StressCNN1D(cfg.num_channels, cfg.num_classes, cfg.label_mode).to(device)
    source.load_state_dict(payload["model_state_dict"], strict=True)
    reference = copy.deepcopy(source).eval().to(device)
    projector = ProjectionHeads(64, cfg.projection_dim, cfg.projector_hidden_dim, cfg.num_classes, len(metadata["A"])).to(device)
    projector.load_state_dict(torch.load(base_fold / "projector.pt", map_location=device, weights_only=False)["state_dict"])
    return metadata, source.eval(), reference, projector.eval()


def result_row(result, subject, experiment, extra=None):
    row = {"subject": subject, "experiment": experiment, "method": result.method, "accuracy": result.accuracy, "macro_f1": result.macro_f1}
    for index, value in enumerate(result.precision): row[f"precision_{index}"] = value
    for index, value in enumerate(result.recall): row[f"recall_{index}"] = value
    for index, value in enumerate(result.f1): row[f"f1_{index}"] = value
    if extra: row.update(extra)
    return row


def save_result(out, prefix, result):
    save_json(out / f"metrics_{prefix}_{result.method}.json", {
        "accuracy": result.accuracy, "macro_f1": result.macro_f1, "precision": result.precision,
        "recall": result.recall, "f1": result.f1, "confusion_matrix": result.confusion,
    })
    write_csv(out / f"diagnostics_{prefix}_{result.method}.csv", result.diagnostics)
    np.savez_compressed(out / f"trace_{prefix}_{result.method}.npz", **result.trace)


def run_target(target, base_root, out_root, follow_cfg, resume=False):
    base_fold = find_base_fold(base_root, target)
    base_metadata = json.loads((base_fold / "split_and_config.json").read_text(encoding="utf-8"))
    merged = dict(base_metadata["config"]); merged.update(follow_cfg)
    cfg = SimpleNamespace(**merged)
    seed_everything(cfg.seed)
    device = device_for(cfg.device)
    b_subject = base_metadata["B"]
    out = Path(out_root) / f"fold_C{target}_B{b_subject}"
    if resume and (out / "summary.csv").exists():
        return read_summary(out / "summary.csv")
    out.mkdir(parents=True, exist_ok=True)
    metadata, source, reference, projector = load_fold_artifacts(base_fold, cfg, device)
    all_data = wesad.load_data_per_subject(cfg)
    c_data, b_data = all_data[target], all_data[b_subject]

    # Exp. 2: train a separate G that controls virtual selected-activation EMA updates.
    bn_selector, bn_selector_info = train_bn_history_selector(reference, projector, source, b_data, cfg, device)
    torch.save({"state_dict": bn_selector.state_dict(), "B": b_subject, "C": target, "purpose": "bn_history_ema"}, out / "bn_history_selector.pt")
    exp2 = {}
    for method in ("mix_all", "mix_random50", "mix_zcenter50", "mix_g50"):
        exp2[method] = evaluate_bn_history(method, source, reference, projector, c_data, cfg, device, selector=bn_selector)
        save_result(out, "exp2", exp2[method])

    # Exp. 3 B-only layer choice: labels score later Q only, never C adaptation.
    conv_diagnostics = {layer: query_ce_delta(source, b_data, cfg, device, layer) for layer in ("conv1", "conv3")}
    candidates = [layer for layer, item in conv_diagnostics.items() if item["mean_query_ce_delta"] < 0.0]
    chosen = min(candidates, key=lambda layer: conv_diagnostics[layer]["mean_query_ce_delta"]) if candidates else None
    conv_selector, conv_selector_info = None, None
    if chosen is not None:
        conv_selector, conv_selector_info = train_selector_for_target(reference, projector, source, b_data, cfg, device, chosen)
        torch.save({"state_dict": conv_selector.state_dict(), "target": chosen, "B": b_subject, "C": target}, out / "conv_selector.pt")
    exp3 = {}
    for method, update in (("norm", None), ("bn_affine", "bn_affine"), ("conv1", "conv1"), ("conv3", "conv3")):
        exp3[method] = evaluate_current_bn_update(method, source, c_data, cfg, device, update_target=update)
        save_result(out, "exp3", exp3[method])
    if chosen is None:
        # Fixed pre-C fallback: the same no-update Norm output is used for all conditional methods.
        for method in ("chosen_full", "chosen_random50", "chosen_g50"):
            result = copy.deepcopy(exp3["norm"]); result.method = method; exp3[method] = result; save_result(out, "exp3", result)
    else:
        for method in ("chosen_full", "chosen_random50", "chosen_g50"):
            exp3[method] = evaluate_current_bn_update(
                method, source, c_data, cfg, device, update_target=chosen,
                selector=conv_selector, reference_model=reference, projector=projector,
            )
            save_result(out, "exp3", exp3[method])

    rows = [result_row(value, target, "exp2") for value in exp2.values()] + [
        result_row(value, target, "exp3", {"chosen_conv_target": chosen or "norm_fallback"}) for value in exp3.values()
    ]
    write_csv(out / "summary.csv", rows)
    save_json(out / "metadata.json", {
        "base_fold": str(base_fold), "A": metadata["A"], "B": b_subject, "C": target,
        "followup_config": follow_cfg, "bn_mixing": {"source": cfg.mix_source_weight, "ema": cfg.mix_ema_weight, "current": cfg.mix_current_weight, "ema_momentum": cfg.mix_ema_momentum},
        "bn_history_selector": bn_selector_info, "conv_query_diagnostics": conv_diagnostics,
        "chosen_conv_target": chosen, "conv_selector_info": conv_selector_info,
        "conv_parameter_shapes": {name: list(dict(source.named_parameters())[name].shape) for name in ("features.0.weight", "features.8.weight")},
    })
    return rows


def read_summary(path):
    with open(path, newline="", encoding="utf-8") as handle: return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-run-dir", default=str(ROOT / "logs/formal_allfold_wesad3_selector_261126"))
    parser.add_argument("--config", default=str(ROOT / "cfg/followup_wesad_3class.yaml"))
    parser.add_argument("--run-dir", default=str(ROOT / "logs/followup_bn_history_conv_261126"))
    parser.add_argument("--target-subject")
    parser.add_argument("--all-folds", action="store_true")
    args = parser.parse_args()
    follow_cfg = load_yaml(args.config)
    targets = sorted(json.loads((Path(args.base_run_dir) / "experiment_config.json").read_text())["targets"])
    if not args.all_folds:
        if not args.target_subject: parser.error("--target-subject is required without --all-folds")
        targets = [args.target_subject]
    root = Path(args.run_dir); root.mkdir(parents=True, exist_ok=True)
    save_json(root / "experiment_config.json", {"base_run_dir": str(Path(args.base_run_dir).resolve()), "followup_config": follow_cfg, "targets": targets})
    all_rows = []
    for target in targets:
        rows = run_target(target, args.base_run_dir, root, follow_cfg, resume=True)
        print(f"Completed C={target}")
        all_rows.extend(rows)
    write_csv(root / "all_folds_summary.csv", all_rows)


if __name__ == "__main__":
    main()
