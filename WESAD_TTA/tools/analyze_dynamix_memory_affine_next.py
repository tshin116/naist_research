"""Analyze the next DynaMix Memory Affine ablation from a result directory."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


NO_AFFINE = "DynaMixBNNoAffineDropoutOff"
GAMMA_BASELINE = "DynaMixGammaOnlyDiv"
SUMMARY_FILE = "source_tent_oftta_comparison.csv"
DIAGNOSTICS_FILE = "ema_tent_batch_diagnostics.csv"


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--large-drop-threshold", type=float, default=-0.05)
    return parser.parse_args()


def method_names(summary):
    return [column.removesuffix("_MacroF1") for column in summary.columns if column.endswith("_MacroF1")]


def safe_corr(left, right):
    valid = pd.DataFrame({"left": left, "right": right}).dropna()
    if len(valid) < 2 or valid.left.nunique() < 2 or valid.right.nunique() < 2:
        return np.nan
    return float(valid.left.corr(valid.right))


def fmt(value):
    return "NA" if pd.isna(value) else f"{value:.4f}"


def analyze(result_dir, large_drop_threshold=-0.05):
    summary = pd.read_csv(result_dir / SUMMARY_FILE)
    diagnostics = pd.read_csv(result_dir / DIAGNOSTICS_FILE)
    methods = method_names(summary)
    subjects = summary[~summary.Subject.isin(["Average", "Std"])].copy()
    average = summary[summary.Subject == "Average"].iloc[0]

    performance_rows = []
    for method in methods:
        row = {
            "Method": method,
            "Accuracy": average.get(f"{method}_Acc", np.nan),
            "Macro-F1": average.get(f"{method}_MacroF1", np.nan),
            "F1-0": average.get(f"{method}_F1_0", np.nan),
            "F1-1": average.get(f"{method}_F1_1", np.nan),
            "F1-2": average.get(f"{method}_F1_2", np.nan),
        }
        for reference, label in [(NO_AFFINE, "Delta vs no-affine"), (GAMMA_BASELINE, "Delta vs gamma baseline")]:
            if f"{reference}_MacroF1" in subjects:
                delta = subjects[f"{method}_MacroF1"] - subjects[f"{reference}_MacroF1"]
                row[label] = float(delta.mean())
                row[f"Improved vs {reference}"] = int((delta > 1e-12).sum())
                row[f"Worse vs {reference}"] = int((delta < -1e-12).sum())
            else:
                row[label] = np.nan
        performance_rows.append(row)
    performance = pd.DataFrame(performance_rows)

    diagnostic_rows = []
    for method, group in diagnostics.groupby("Method", sort=False):
        if "batch_index" not in group:
            continue
        final = group.sort_values(["Subject", "batch_index"]).groupby("Subject").tail(1)
        per_subject = group.groupby("Subject").agg(
            replay_num_classes_mean=("replay_num_classes", "mean"),
            effective_lr_mean=("effective_lr", "mean"),
            effective_steps_mean=("effective_steps", "mean"),
            predicted_max_class_ratio_mean=("predicted_max_class_ratio", "mean"),
            predicted_num_classes_mean=("predicted_num_classes", "mean"),
        ).reset_index()
        final_cols = final[["Subject", "gamma_l2_change", "beta_l2_change"]]
        per_subject = per_subject.merge(final_cols, on="Subject", how="left")
        if f"{method}_MacroF1" in subjects and f"{NO_AFFINE}_MacroF1" in subjects:
            gains = subjects[["Subject"]].copy()
            gains["gain"] = (
                subjects[f"{method}_MacroF1"].to_numpy()
                - subjects[f"{NO_AFFINE}_MacroF1"].to_numpy()
            )
            per_subject = per_subject.merge(gains[["Subject", "gain"]], on="Subject", how="left")
            gamma_corr = safe_corr(per_subject["gain"], per_subject["gamma_l2_change"])
            coverage_corr = safe_corr(per_subject["gain"], per_subject["replay_num_classes_mean"])
        else:
            gamma_corr = coverage_corr = np.nan
        replay = group[group.replay_batch_size.fillna(0) > 0]
        diagnostic_rows.append({
            "Method": method,
            "1-class replay": int((replay.replay_num_classes == 1).sum()),
            "2-class replay": int((replay.replay_num_classes == 2).sum()),
            "3-class replay": int((replay.replay_num_classes == 3).sum()),
            "Class-2 replay coverage": float((replay.get("replay_class_2_count", 0) > 0).mean()) if len(replay) else np.nan,
            "Mean replay classes": float(replay.replay_num_classes.mean()) if len(replay) else np.nan,
            "Mean effective LR": float(group.effective_lr.mean()),
            "Mean effective steps": float(group.effective_steps.mean()),
            "Final gamma L2": float(final.gamma_l2_change.mean()),
            "Final beta L2": float(final.beta_l2_change.mean()),
            "Predicted max-class ratio": float(group.predicted_max_class_ratio.mean()),
            "Predicted num classes": float(group.predicted_num_classes.mean()),
            "Gain-gamma correlation": gamma_corr,
            "Gain-coverage correlation": coverage_corr,
        })
    diagnostic_summary = pd.DataFrame(diagnostic_rows)

    large_drops = []
    if f"{GAMMA_BASELINE}_MacroF1" in subjects:
        for method in methods:
            delta = subjects[f"{method}_MacroF1"] - subjects[f"{GAMMA_BASELINE}_MacroF1"]
            for subject, value in zip(subjects.Subject, delta):
                if value <= large_drop_threshold:
                    large_drops.append({"Method": method, "Subject": subject, "Delta": float(value)})
    large_drops = pd.DataFrame(large_drops, columns=["Method", "Subject", "Delta"])
    return performance, diagnostic_summary, large_drops


def markdown_table(frame, columns):
    if frame.empty:
        return "No rows."
    header = "| " + " | ".join(columns) + " |"
    separator = "| " + " | ".join(["---"] * len(columns)) + " |"
    rows = []
    for _, row in frame.iterrows():
        values = []
        for column in columns:
            value = row[column]
            values.append(fmt(value) if isinstance(value, (float, np.floating)) else str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join([header, separator, *rows])


def render_markdown(result_dir, performance, diagnostics, large_drops):
    performance_columns = [
        "Method", "Accuracy", "Macro-F1", "F1-0", "F1-1", "F1-2",
        "Delta vs no-affine", "Delta vs gamma baseline",
        f"Improved vs {NO_AFFINE}", f"Worse vs {NO_AFFINE}",
        f"Improved vs {GAMMA_BASELINE}", f"Worse vs {GAMMA_BASELINE}",
    ]
    diagnostic_columns = [
        "Method", "1-class replay", "2-class replay", "3-class replay",
        "Class-2 replay coverage", "Mean replay classes", "Mean effective LR",
        "Mean effective steps", "Final gamma L2", "Final beta L2",
        "Predicted max-class ratio", "Predicted num classes",
        "Gain-gamma correlation", "Gain-coverage correlation",
    ]
    drop_columns = ["Method", "Subject", "Delta"]
    return "\n".join([
        "# DynaMix Memory Affine Next Ablation",
        "",
        f"Result directory: `{result_dir}`",
        "",
        "## Performance",
        "",
        markdown_table(performance, performance_columns),
        "",
        "## Replay And Affine Diagnostics",
        "",
        markdown_table(diagnostics, diagnostic_columns),
        "",
        "## Large Subject-level Drops",
        "",
        markdown_table(large_drops, drop_columns),
        "",
    ])


def main():
    args = parse_args()
    result_dir = args.result_dir.resolve()
    performance, diagnostics, large_drops = analyze(result_dir, args.large_drop_threshold)
    output = args.output or result_dir / "dynamix_memory_affine_next_analysis.md"
    output.write_text(render_markdown(result_dir, performance, diagnostics, large_drops), encoding="utf-8")
    performance.to_csv(result_dir / "dynamix_memory_affine_next_performance.csv", index=False)
    diagnostics.to_csv(result_dir / "dynamix_memory_affine_next_diagnostics.csv", index=False)
    print(f"Analysis saved to: {output}")


if __name__ == "__main__":
    main()
