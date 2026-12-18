"""Analyze the matched learning-rate sweep for minimal affine probes."""

import argparse
import math
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import wilcoxon


GAMMA_ONLY_SPECS = [
    (1e-4, "MinimalCurrentLR1e4", "MinimalMemoryLR1e4"),
    (5e-4, "MinimalCurrentLR5e4", "MinimalMemoryLR5e4"),
    (1e-3, "MinimalCurrentLR1e3", "MinimalMemoryLR1e3"),
    (2e-3, "MinimalCurrentLR2e3", "MinimalMemoryLR2e3"),
]
GAMMA_BETA_SPECS = [
    (1e-4, "MinimalCurrentGBLR1e4", "MinimalMemoryGBLR1e4"),
    (5e-4, "MinimalCurrentGBLR5e4", "MinimalMemoryGBLR5e4"),
    (1e-3, "MinimalCurrentGBLR1e3", "MinimalMemoryGBLR1e3"),
    (2e-3, "MinimalCurrentGBLR2e3", "MinimalMemoryGBLR2e3"),
]
BASELINE = "OnlinePercentileDynaMixBNSmoothed"


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("result_dir", type=Path)
    parser.add_argument(
        "--affine-mode", choices=["gamma_only", "gamma_beta"], default="gamma_only"
    )
    return parser.parse_args()


def mean_ci(series):
    mean = float(series.mean())
    ci95 = 1.96 * float(series.std(ddof=1)) / math.sqrt(len(series))
    return mean, ci95


def paired_stats(current, memory):
    diff = memory - current
    wins = int((diff > 1e-12).sum())
    losses = int((diff < -1e-12).sum())
    ties = int(len(diff) - wins - losses)
    if ties == len(diff):
        p_value = 1.0
    else:
        p_value = float(wilcoxon(memory, current, zero_method="wilcox").pvalue)
    return float(diff.mean()), wins, ties, losses, p_value


def plot_metric(summary, specs, metric, ylabel, output_path, baseline_value, affine_mode):
    figure, axis = plt.subplots(figsize=(6.2, 3.8))
    plotted_values = [baseline_value]
    for probe, color, marker in [
        ("Current", "#2166ac", "o"),
        ("Balanced replay", "#b2182b", "s"),
    ]:
        rows = summary[summary["Probe"] == probe].sort_values("LearningRate")
        plotted_values.extend(rows[f"{metric}_Mean"].tolist())
        axis.plot(
            rows["LearningRate"],
            rows[f"{metric}_Mean"],
            color=color,
            marker=marker,
            linewidth=1.8,
            label=probe,
        )
    axis.axhline(
        baseline_value,
        color="#333333",
        linestyle="--",
        linewidth=1.5,
        label="OP-BN Smoothed (no affine update)",
    )
    axis.set_xscale("log")
    axis.set_xticks([spec[0] for spec in specs])
    axis.set_xticklabels(["1e-4", "5e-4", "1e-3", "2e-3"])
    affine_label = "gamma+beta" if affine_mode == "gamma_beta" else "gamma-only"
    axis.set_xlabel(f"Learning rate (one {affine_label} entropy step)")
    axis.set_ylabel(ylabel)
    value_span = max(plotted_values) - min(plotted_values)
    padding = max(0.0015, value_span * 0.25)
    axis.set_ylim(min(plotted_values) - padding, max(plotted_values) + padding)
    axis.grid(axis="y", linestyle="--", alpha=0.35)
    axis.legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(output_path, dpi=240)
    plt.close(figure)


def main():
    args = parse_args()
    result_dir = args.result_dir.resolve()
    specs = GAMMA_BETA_SPECS if args.affine_mode == "gamma_beta" else GAMMA_ONLY_SPECS
    output_prefix = (
        "minimal_probe_gamma_beta_lr_sweep"
        if args.affine_mode == "gamma_beta"
        else "minimal_probe_lr_sweep"
    )
    comparison = pd.read_csv(result_dir / "source_tent_oftta_comparison.csv")
    subjects = comparison[~comparison["Subject"].isin(["Average", "Std"])].copy()
    diagnostics_path = result_dir / "ema_tent_batch_diagnostics.csv"
    diagnostics = pd.read_csv(diagnostics_path) if diagnostics_path.exists() else pd.DataFrame()

    baseline_macro = float(subjects[f"{BASELINE}_MacroF1"].mean())
    baseline_f1_2 = float(subjects[f"{BASELINE}_F1_2"].mean())
    summary_rows = []
    paired_rows = []

    for learning_rate, current_name, memory_name in specs:
        for probe, method_name in [
            ("Current", current_name),
            ("Balanced replay", memory_name),
        ]:
            macro_mean, macro_ci = mean_ci(subjects[f"{method_name}_MacroF1"])
            f1_2_mean, f1_2_ci = mean_ci(subjects[f"{method_name}_F1_2"])
            gamma_final = float("nan")
            beta_final = float("nan")
            if not diagnostics.empty:
                method_diag = diagnostics[diagnostics["Method"] == method_name]
                if not method_diag.empty:
                    final_per_subject = method_diag.groupby("Subject", sort=False).tail(1)
                    gamma_final = float(final_per_subject["gamma_l2_from_source"].mean())
                    if "beta_l2_from_source" in final_per_subject:
                        beta_final = float(final_per_subject["beta_l2_from_source"].mean())
            summary_rows.append(
                {
                    "LearningRate": learning_rate,
                    "Probe": probe,
                    "MacroF1_Mean": macro_mean,
                    "MacroF1_CI95": macro_ci,
                    "F1_2_Mean": f1_2_mean,
                    "F1_2_CI95": f1_2_ci,
                    "GammaL2_Final_Mean": gamma_final,
                    "BetaL2_Final_Mean": beta_final,
                }
            )

        delta, wins, ties, losses, p_value = paired_stats(
            subjects[f"{current_name}_MacroF1"],
            subjects[f"{memory_name}_MacroF1"],
        )
        paired_rows.append(
            {
                "LearningRate": learning_rate,
                "MemoryMinusCurrent_MacroF1": delta,
                "Wins": wins,
                "Ties": ties,
                "Losses": losses,
                "WilcoxonP": p_value,
            }
        )

    summary = pd.DataFrame(summary_rows)
    paired = pd.DataFrame(paired_rows)
    summary.to_csv(result_dir / f"{output_prefix}_summary.csv", index=False)
    paired.to_csv(result_dir / f"{output_prefix}_paired.csv", index=False)

    plot_metric(
        summary,
        specs,
        "MacroF1",
        "Macro-F1",
        result_dir / f"{output_prefix}_macro_f1.png",
        baseline_macro,
        args.affine_mode,
    )
    plot_metric(
        summary,
        specs,
        "F1_2",
        "Class-2 F1",
        result_dir / f"{output_prefix}_f1_2.png",
        baseline_f1_2,
        args.affine_mode,
    )

    for column, label, suffix in [
        ("GammaL2_Final_Mean", "Final gamma L2 change", "gamma_l2"),
        ("BetaL2_Final_Mean", "Final beta L2 change", "beta_l2"),
    ]:
        figure, axis = plt.subplots(figsize=(6.2, 3.8))
        for probe, color, marker in [
            ("Current", "#2166ac", "o"),
            ("Balanced replay", "#b2182b", "s"),
        ]:
            rows = summary[summary["Probe"] == probe].sort_values("LearningRate")
            axis.plot(
                rows["LearningRate"],
                rows[column],
                color=color,
                marker=marker,
                linewidth=1.8,
                label=probe,
            )
        axis.set_xscale("log")
        axis.set_xticks([spec[0] for spec in specs])
        axis.set_xticklabels(["1e-4", "5e-4", "1e-3", "2e-3"])
        affine_label = "gamma+beta" if args.affine_mode == "gamma_beta" else "gamma-only"
        axis.set_xlabel(f"Learning rate (one {affine_label} entropy step)")
        axis.set_ylabel(label)
        axis.grid(axis="y", linestyle="--", alpha=0.35)
        axis.legend(frameon=False)
        figure.tight_layout()
        figure.savefig(result_dir / f"{output_prefix}_{suffix}.png", dpi=240)
        plt.close(figure)

    lines = [
        "# Minimal Probe Learning-Rate Sensitivity",
        "",
        f"- OP-BN Smoothed baseline Macro-F1: `{baseline_macro:.6f}`",
        f"- OP-BN Smoothed baseline class-2 F1: `{baseline_f1_2:.6f}`",
        f"- Affine update mode: `{args.affine_mode}`.",
        "- Current and replay probes use identical one-step entropy updates.",
        "- The only intended difference is adaptation-batch composition.",
        "",
        "## Performance",
        "",
        "| LR | Current Macro-F1 | Replay Macro-F1 | Current F1-2 | Replay F1-2 | Current gamma L2 | Replay gamma L2 | Current beta L2 | Replay beta L2 |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for learning_rate, _, _ in specs:
        current = summary[
            (summary["LearningRate"] == learning_rate) & (summary["Probe"] == "Current")
        ].iloc[0]
        memory = summary[
            (summary["LearningRate"] == learning_rate)
            & (summary["Probe"] == "Balanced replay")
        ].iloc[0]
        lines.append(
            f"| {learning_rate:g} | {current.MacroF1_Mean:.6f} | "
            f"{memory.MacroF1_Mean:.6f} | {current.F1_2_Mean:.6f} | "
            f"{memory.F1_2_Mean:.6f} | {current.GammaL2_Final_Mean:.6f} | "
            f"{memory.GammaL2_Final_Mean:.6f} | {current.BetaL2_Final_Mean:.6f} | "
            f"{memory.BetaL2_Final_Mean:.6f} |"
        )
    lines.extend(
        [
            "",
            "## Paired Replay Effect",
            "",
            "| LR | Replay - Current | Win/Tie/Loss | Wilcoxon p |",
            "|---:|---:|---:|---:|",
        ]
    )
    for row in paired.itertuples(index=False):
        lines.append(
            f"| {row.LearningRate:g} | {row.MemoryMinusCurrent_MacroF1:+.6f} | "
            f"{row.Wins}/{row.Ties}/{row.Losses} | {row.WilcoxonP:.6g} |"
        )
    (result_dir / f"{output_prefix}_analysis.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
