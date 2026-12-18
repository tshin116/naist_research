"""Analyze current-batch and replay BN-affine updates over an online stream."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


BN_ONLY = "DynaMixHighTrustBNOptunaDev5"
CURRENT_1 = "DynaMixCurrentGammaHighTrustOptuna1"
REPLAY_1 = "DynaMixMemoryGammaOptunaDev5"
CURRENT_5 = "DynaMixCurrentGammaHighTrustDefault5"
REPLAY_5 = "DynaMixMemoryGammaHighTrustDefault5"
METHODS = [BN_ONLY, CURRENT_1, REPLAY_1, CURRENT_5, REPLAY_5]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir", type=Path)
    return parser.parse_args()


def mean_or_nan(series):
    return float(series.mean()) if len(series) else np.nan


def performance_table(summary):
    average = summary.loc[summary.Subject == "Average"].iloc[0]
    rows = []
    for method in METHODS:
        if f"{method}_MacroF1" not in summary:
            continue
        rows.append({
            "Method": method,
            "Accuracy": average[f"{method}_Acc"],
            "Macro-F1": average[f"{method}_MacroF1"],
            "F1-0": average[f"{method}_F1_0"],
            "F1-1": average[f"{method}_F1_1"],
            "F1-2": average[f"{method}_F1_2"],
            "Delta_vs_BN_only": average[f"{method}_MacroF1"] - average[f"{BN_ONLY}_MacroF1"],
        })
    return pd.DataFrame(rows)


def method_table(diagnostics):
    rows = []
    for method in METHODS:
        group = diagnostics[diagnostics.Method == method].sort_values(["Subject", "batch_index"])
        if group.empty:
            continue
        final = group.groupby("Subject").tail(1)
        replay = group[group.replay_batch_size.fillna(0) > 0]
        replay_samples = replay.replay_batch_size.sum()
        rows.append({
            "Method": method,
            "Subjects": group.Subject.nunique(),
            "Input_batches": len(group),
            "Updates": int(group.entropy_updated.fillna(False).astype(bool).sum()),
            "Mean_batches_per_subject": len(group) / group.Subject.nunique(),
            "Memory_added_entries": group.memory_added_entries.sum(),
            "Replay_samples": replay_samples,
            "Replay_current_samples": replay.replay_current_batch_count.sum(),
            "Replay_past_samples": replay.replay_past_count.sum(),
            "Replay_current_ratio_weighted": (
                replay.replay_current_batch_count.sum() / replay_samples if replay_samples else np.nan
            ),
            "One_class_replay_batches": int((replay.replay_num_classes == 1).sum()),
            "Two_class_replay_batches": int((replay.replay_num_classes == 2).sum()),
            "Three_class_replay_batches": int((replay.replay_num_classes == 3).sum()),
            "Mean_replay_num_classes": mean_or_nan(replay.replay_num_classes),
            "Final_gamma_l2": mean_or_nan(final.gamma_l2_change),
            "Final_beta_l2": mean_or_nan(final.beta_l2_change),
            "Predicted_max_class_ratio": mean_or_nan(group.predicted_max_class_ratio),
            "Predicted_num_classes": mean_or_nan(group.predicted_num_classes),
        })
    return pd.DataFrame(rows)


def batch_table(diagnostics):
    columns = [
        "batch_size", "batch_accuracy", "memory_total_size", "memory_added_entries",
        "replay_batch_size", "replay_unique_samples", "replay_current_batch_count",
        "replay_past_count", "replay_current_batch_ratio", "replay_age_samples_mean",
        "replay_num_classes", "replay_class_0_count", "replay_class_1_count",
        "replay_class_2_count", "gamma_update_l2_this_batch", "gamma_l2_change",
        "predicted_max_class_ratio", "predicted_num_classes",
    ]
    present = [column for column in columns if column in diagnostics]
    table = diagnostics.groupby(["Method", "batch_index"], as_index=False).agg(
        Num_subjects=("Subject", "nunique"), **{column: (column, "mean") for column in present}
    )
    return table[table.Method.isin(METHODS)]


def subject_deltas(summary):
    subjects = summary[~summary.Subject.isin(["Average", "Std"])].copy()
    rows = []
    for replay, current, steps in [(REPLAY_1, CURRENT_1, 1), (REPLAY_5, CURRENT_5, 5)]:
        if f"{replay}_MacroF1" not in subjects or f"{current}_MacroF1" not in subjects:
            continue
        for _, row in subjects.iterrows():
            rows.append({
                "Steps": steps,
                "Subject": row.Subject,
                "Current_MacroF1": row[f"{current}_MacroF1"],
                "Replay_MacroF1": row[f"{replay}_MacroF1"],
                "Replay_minus_current": row[f"{replay}_MacroF1"] - row[f"{current}_MacroF1"],
                "Replay_minus_BN_only": row[f"{replay}_MacroF1"] - row[f"{BN_ONLY}_MacroF1"],
            })
    return pd.DataFrame(rows)


def md_table(frame, columns, digits=4):
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join(["---"] * len(columns)) + " |"]
    for _, row in frame.iterrows():
        values = []
        for column in columns:
            value = row[column]
            values.append(f"{value:.{digits}f}" if isinstance(value, (float, np.floating)) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def render(result_dir, performance, methods, batches, deltas):
    replay1 = batches[batches.Method == REPLAY_1]
    perf_columns = ["Method", "Accuracy", "Macro-F1", "F1-2", "Delta_vs_BN_only"]
    method_columns = [
        "Method", "Input_batches", "Updates", "Memory_added_entries", "Replay_samples",
        "Replay_current_ratio_weighted", "One_class_replay_batches", "Two_class_replay_batches",
        "Three_class_replay_batches", "Final_gamma_l2", "Predicted_max_class_ratio",
    ]
    batch_columns = [
        "batch_index", "Num_subjects", "batch_size", "batch_accuracy", "memory_total_size",
        "memory_added_entries", "replay_batch_size", "replay_num_classes",
        "replay_current_batch_ratio", "replay_past_count", "gamma_update_l2_this_batch",
    ]
    one_delta = deltas[deltas.Steps == 1].Replay_minus_current.mean()
    five_delta = deltas[deltas.Steps == 5].Replay_minus_current.mean()
    return "\n".join([
        "# Replay Batch and BN Affine Update Analysis", "",
        f"Result directory: `{result_dir}`", "",
        "## Experimental Question", "",
        "The same Optuna-selected DynaMixBN statistics are used to separate the effects of no affine update, current-batch gamma update, and replay gamma update. All updates use predict-then-adapt, so the update after batch t affects batch t+1.", "",
        "## Performance", "", md_table(performance, perf_columns), "",
        "## Update and Replay Summary", "", md_table(methods, method_columns), "",
        "## Replay 1-Step Dynamics by Input Batch", "", md_table(replay1, batch_columns), "",
        "## Replay Versus Current-Batch Update", "",
        f"- At 1 step, mean replay minus current Macro-F1 is `{one_delta:.6f}`.",
        f"- At 5 steps, mean replay minus current Macro-F1 is `{five_delta:.6f}`.",
        "- The first replay update is current-only and one-class because no past memory exists. Balanced replay cannot create a class that has not yet been predicted.",
        "- From later batches, replay contains historical samples and reaches three pseudo classes. It therefore performs the intended balancing and reuse operation.",
        "- The 1-step gamma change is too small to change predictions relative to current-only updating in this run.",
        "- Five steps move gamma strongly. Replay reduces the damage relative to current-only updating, but neither exceeds BN-only overall.", "",
        "## Conclusion", "",
        "Replay construction is functioning and is not structurally meaningless. Its balancing benefit appears under stronger updates. However, with the optimized BN statistics used here, gamma adaptation provides no positive incremental benefit: 1 step is effectively inert at the prediction level, while 5 steps tends to amplify pseudo-label bias. The remaining direct test is a warm-up ablation that skips early one-class replay updates.", "",
    ])


def main():
    args = parse_args()
    result_dir = args.result_dir.resolve()
    summary = pd.read_csv(result_dir / "source_tent_oftta_comparison.csv")
    diagnostics = pd.read_csv(result_dir / "ema_tent_batch_diagnostics.csv")
    performance = performance_table(summary)
    methods = method_table(diagnostics)
    batches = batch_table(diagnostics)
    deltas = subject_deltas(summary)
    performance.to_csv(result_dir / "replay_update_performance.csv", index=False)
    methods.to_csv(result_dir / "replay_update_method_summary.csv", index=False)
    batches.to_csv(result_dir / "replay_update_batch_dynamics.csv", index=False)
    deltas.to_csv(result_dir / "replay_update_subject_deltas.csv", index=False)
    output = result_dir / "replay_update_analysis.md"
    output.write_text(render(result_dir, performance, methods, batches, deltas), encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
