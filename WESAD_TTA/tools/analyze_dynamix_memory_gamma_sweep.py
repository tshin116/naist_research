"""Analyze DynaMix gamma-only memory hyperparameter sweeps."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


NO_AFFINE = "DynaMixBNNoAffineDropoutOff"
DYNAMIX_TENT = "DynaMixEMATentDropoutOff"
PREDICT_BASELINE = "DynaMixGammaOnlyDiv"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--large-change-threshold", type=float, default=0.05)
    return parser.parse_args()


def safe_corr(left, right):
    values = pd.DataFrame({"left": left, "right": right}).dropna()
    if len(values) < 2 or values.left.nunique() < 2 or values.right.nunique() < 2:
        return np.nan
    return float(values.left.corr(values.right))


def methods_from_summary(summary):
    return [column.removesuffix("_MacroF1") for column in summary if column.endswith("_MacroF1")]


def analyze(result_dir, large_change_threshold=0.05):
    summary = pd.read_csv(result_dir / "source_tent_oftta_comparison.csv")
    diagnostics = pd.read_csv(result_dir / "ema_tent_batch_diagnostics.csv")
    subjects = summary[~summary.Subject.isin(["Average", "Std"])].copy()
    average = summary[summary.Subject == "Average"].iloc[0]
    methods = methods_from_summary(summary)

    performance_rows = []
    change_rows = []
    references = [
        (NO_AFFINE, "no-affine"),
        (DYNAMIX_TENT, "DynaMix EMA-Tent"),
        (PREDICT_BASELINE, "predict baseline"),
    ]
    for method in methods:
        row = {
            "Method": method,
            "Accuracy": average.get(f"{method}_Acc", np.nan),
            "Macro-F1": average.get(f"{method}_MacroF1", np.nan),
            "F1-0": average.get(f"{method}_F1_0", np.nan),
            "F1-1": average.get(f"{method}_F1_1", np.nan),
            "F1-2": average.get(f"{method}_F1_2", np.nan),
        }
        for reference, label in references:
            reference_column = f"{reference}_MacroF1"
            if reference_column not in subjects:
                continue
            delta = subjects[f"{method}_MacroF1"] - subjects[reference_column]
            row[f"Delta vs {label}"] = float(delta.mean())
            row[f"Improved vs {label}"] = int((delta > 1e-12).sum())
            row[f"Worse vs {label}"] = int((delta < -1e-12).sum())
            if label == "predict baseline":
                class2_delta = subjects.get(f"{method}_F1_2", np.nan) - subjects.get(f"{reference}_F1_2", np.nan)
                row["F1-2 delta vs predict baseline"] = float(class2_delta.mean())
                for subject, macro_delta, f1_2_delta in zip(subjects.Subject, delta, class2_delta):
                    if abs(macro_delta) >= large_change_threshold:
                        change_rows.append({
                            "Method": method,
                            "Subject": subject,
                            "Macro-F1 delta": float(macro_delta),
                            "F1-2 delta": float(f1_2_delta),
                        })
        performance_rows.append(row)
    performance = pd.DataFrame(performance_rows)

    diagnostic_rows = []
    for method, group in diagnostics.groupby("Method", sort=False):
        required = {"replay_num_classes", "gamma_l2_change", "predicted_max_class_ratio"}
        if not required.issubset(group.columns) or group.replay_num_classes.isna().all():
            continue
        group = group.copy()
        final = group.sort_values(["Subject", "batch_index"]).groupby("Subject").tail(1)
        per_subject = group.groupby("Subject").agg(
            replay_classes=("replay_num_classes", "mean"),
            memory_size=("memory_total_size", "mean"),
            predicted_max_ratio=("predicted_max_class_ratio", "mean"),
            predicted_classes=("predicted_num_classes", "mean"),
        ).reset_index()
        class2 = group.assign(has_class2=group.get("replay_class_2_count", 0).fillna(0) > 0)
        class2_subject = class2.groupby("Subject").has_class2.mean().rename("class2_coverage").reset_index()
        per_subject = per_subject.merge(class2_subject, on="Subject", how="left")
        per_subject = per_subject.merge(
            final[["Subject", "gamma_l2_change", "beta_l2_change"]], on="Subject", how="left"
        )
        if f"{method}_MacroF1" in subjects and f"{NO_AFFINE}_MacroF1" in subjects:
            gains = subjects[["Subject"]].copy()
            gains["gain"] = subjects[f"{method}_MacroF1"].to_numpy() - subjects[f"{NO_AFFINE}_MacroF1"].to_numpy()
            per_subject = per_subject.merge(gains, on="Subject", how="left")
            gamma_corr = safe_corr(per_subject.gain, per_subject.gamma_l2_change)
            replay_corr = safe_corr(per_subject.gain, per_subject.replay_classes)
            class2_corr = safe_corr(per_subject.gain, per_subject.class2_coverage)
        else:
            gamma_corr = replay_corr = class2_corr = np.nan
        replay = group[group.replay_batch_size.fillna(0) > 0]
        diagnostic_rows.append({
            "Method": method,
            "1-class replay": int((replay.replay_num_classes == 1).sum()),
            "2-class replay": int((replay.replay_num_classes == 2).sum()),
            "3-class replay": int((replay.replay_num_classes == 3).sum()),
            "Mean replay classes": float(replay.replay_num_classes.mean()) if len(replay) else np.nan,
            "Class-2 replay coverage": float((replay.get("replay_class_2_count", 0) > 0).mean()) if len(replay) else np.nan,
            "Mean memory size": float(group.memory_total_size.mean()),
            "Final gamma L2": float(final.gamma_l2_change.mean()),
            "Final beta L2": float(final.beta_l2_change.mean()),
            "Predicted max-class ratio": float(group.predicted_max_class_ratio.mean()),
            "Predicted num classes": float(group.predicted_num_classes.mean()),
            "Gain-gamma correlation": gamma_corr,
            "Gain-replay-classes correlation": replay_corr,
            "Gain-class2-coverage correlation": class2_corr,
        })
    return performance, pd.DataFrame(diagnostic_rows), pd.DataFrame(change_rows)


def fmt(value):
    return "NA" if pd.isna(value) else f"{value:.4f}"


def markdown_table(frame, columns):
    if frame.empty:
        return "No rows."
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in frame.iterrows():
        values = [fmt(row[column]) if isinstance(row[column], (float, np.floating)) else str(row[column]) for column in columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def render(result_dir, performance, diagnostics, changes):
    perf_columns = [
        "Method", "Accuracy", "Macro-F1", "F1-0", "F1-1", "F1-2",
        "Delta vs no-affine", "Delta vs DynaMix EMA-Tent", "Delta vs predict baseline",
        "F1-2 delta vs predict baseline", "Improved vs no-affine", "Worse vs no-affine",
    ]
    diag_columns = [
        "Method", "1-class replay", "2-class replay", "3-class replay", "Mean replay classes",
        "Class-2 replay coverage", "Mean memory size", "Final gamma L2", "Final beta L2",
        "Predicted max-class ratio", "Predicted num classes", "Gain-gamma correlation",
        "Gain-replay-classes correlation", "Gain-class2-coverage correlation",
    ]
    change_columns = ["Method", "Subject", "Macro-F1 delta", "F1-2 delta"]
    return "\n".join([
        "# DynaMix Memory Gamma Sweep", "", f"Result directory: `{result_dir}`", "",
        "## Performance", "", markdown_table(performance, perf_columns), "",
        "## Replay And Stability", "", markdown_table(diagnostics, diag_columns), "",
        "## Large Subject-level Changes", "", markdown_table(changes, change_columns), "",
    ])


def main():
    args = parse_args()
    result_dir = args.result_dir.resolve()
    performance, diagnostics, changes = analyze(result_dir, args.large_change_threshold)
    output = args.output or result_dir / "dynamix_memory_gamma_sweep_analysis.md"
    output.write_text(render(result_dir, performance, diagnostics, changes), encoding="utf-8")
    performance.to_csv(result_dir / "dynamix_memory_gamma_sweep_performance.csv", index=False)
    diagnostics.to_csv(result_dir / "dynamix_memory_gamma_sweep_diagnostics.csv", index=False)
    changes.to_csv(result_dir / "dynamix_memory_gamma_sweep_large_changes.csv", index=False)
    print(f"Analysis saved to: {output}")


if __name__ == "__main__":
    main()
