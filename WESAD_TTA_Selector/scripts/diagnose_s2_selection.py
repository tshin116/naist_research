"""Diagnose whether selected S2 windows change BN affine updates and later predictions.

This reads a completed selector fold, never retrains A/P/G, and writes only a
separate diagnostic directory. It is intended for the short C=S2, B=S3 run.
"""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_processing import wesad
from models.cnn1d import StressCNN1D
from selector.core import ProjectionHeads, WindowSelector, evaluate_online


def load_fold(path: Path, device: torch.device):
    metadata = json.loads((path / "split_and_config.json").read_text(encoding="utf-8"))
    cfg = SimpleNamespace(**metadata["config"])
    source_path = Path(metadata.get("source_model_snapshot", metadata["source_checkpoint"]))
    source_payload = torch.load(source_path, map_location=device, weights_only=False)
    source = StressCNN1D(cfg.num_channels, cfg.num_classes, cfg.label_mode).to(device)
    source.load_state_dict(source_payload["model_state_dict"], strict=True)
    reference = copy.deepcopy(source).eval().to(device)
    projector = ProjectionHeads(
        source.classifier[3].out_features, cfg.projection_dim, cfg.projector_hidden_dim,
        cfg.num_classes, len(metadata["A"]),
    ).to(device)
    projector.load_state_dict(torch.load(path / "projector.pt", map_location=device, weights_only=False)["state_dict"])
    selectors = {}
    for key, personal in (("personal", True), ("entropy", False)):
        selector = WindowSelector(cfg.projection_dim, cfg.selector_hidden_dim, personal).to(device)
        selector.load_state_dict(torch.load(path / f"selector_{key}.pt", map_location=device, weights_only=False)["state_dict"])
        selectors[key] = selector.eval()
    return metadata, cfg, source.eval(), reference, projector.eval(), selectors


def rowwise_comparison(reference, other):
    rows = []
    for ref, item in zip(reference.trace, other.trace):
        logits_delta = np.abs(ref["logits"] - item["logits"])
        rows.append({
            "batch_index": ref["batch_index"],
            "mean_abs_logit_delta_vs_norm": float(logits_delta.mean()),
            "max_abs_logit_delta_vs_norm": float(logits_delta.max()),
            "prediction_disagreement_vs_norm": int((ref["prediction"] != item["prediction"]).sum()),
            "is_first_batch": int(ref["batch_index"] == 0),
            "is_immediately_after_first_update": int(ref["batch_index"] == 1),
        })
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fold-dir", default=str(ROOT / "logs/selector_CS2_BS3_261126_093130"))
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fold_dir = Path(args.fold_dir).resolve()
    metadata, cfg, source, reference, projector, selectors = load_fold(fold_dir, device)
    data = wesad.load_data_per_subject(cfg)[metadata["C"]]
    methods = ["norm", "full", "z_center", "selector_personal"]
    results = {
        method: evaluate_online(method, source, reference, projector, selectors, data, cfg, device, return_trace=True)
        for method in methods
    }
    out = fold_dir / "selection_diagnosis"
    out.mkdir(exist_ok=True)

    # Selection overlap and score degeneracy for the two half-window methods.
    overlaps, updates, prediction_rows = [], [], []
    for center, proposed in zip(results["z_center"].trace, results["selector_personal"].trace):
        a, b = set(center["selected_indices"].tolist()), set(proposed["selected_indices"].tolist())
        scores = proposed["scores"]
        overlaps.append({
            "batch_index": center["batch_index"], "batch_size": len(scores), "selected_count": len(a),
            "overlap_count": len(a & b), "overlap_fraction_of_k": len(a & b) / max(len(a), 1),
            "selector_score_min": float(scores.min()), "selector_score_max": float(scores.max()),
            "selector_score_std": float(scores.std()), "selector_unique_score_count": int(np.unique(scores).size),
        })
    for method, result in results.items():
        for row in result.diagnostics:
            updates.append({"method": method, "batch_index": row["batch_index"], "update_applied": row["update_applied"],
                            "gamma_step_l2": row["gamma_step_l2"], "beta_step_l2": row["beta_step_l2"],
                            "selected_count": row["selected_count"]})
    for method in ["full", "z_center", "selector_personal"]:
        for row in rowwise_comparison(results["norm"], results[method]):
            prediction_rows.append({"method": method, **row})
    between = 0
    for center, proposed in zip(results["z_center"].trace, results["selector_personal"].trace):
        between += int((center["prediction"] != proposed["prediction"]).sum())
    summary = {
        "fold_dir": str(fold_dir), "C": metadata["C"], "B": metadata["B"], "methods_macro_f1": {k: v.macro_f1 for k, v in results.items()},
        "z_center_vs_selector_personal_total_prediction_disagreement": between,
        "selection_overlap_mean": float(np.mean([x["overlap_fraction_of_k"] for x in overlaps])),
        "selector_score_std_mean": float(np.mean([x["selector_score_std"] for x in overlaps])),
    }
    for name, rows in (("selection_overlap.csv", overlaps), ("affine_updates.csv", updates), ("prediction_comparison.csv", prediction_rows)):
        with open(out / name, "w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
