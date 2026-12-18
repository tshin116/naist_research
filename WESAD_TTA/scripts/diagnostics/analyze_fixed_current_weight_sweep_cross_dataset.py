"""Aggregate fixed-current-weight sweeps across WESAD, CASE, and EmoWear."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


DYNAMIC = "OnlinePercentileDynaMixBNSmoothed"
FIXED = {
    0.0: "FixedWB000PreserveEMA",
    0.2: "FixedWB020PreserveEMA",
    0.4: "FixedWB040PreserveEMA",
    0.6: "FixedWB060PreserveEMA",
    0.8: "FixedWB080PreserveEMA",
    1.0: "FixedWB100PreserveEMA",
}
RUNS = {
    "WESAD 3-class": [Path("logs/wesad/compare_source_tent_oftta/260716_140220_WESAD3class_FixedCurrentWeightSweep_260716")],
    "CASE arousal": [Path("logs/case/compare_source_tent_oftta/260716_150119_CASEArousal_FixedCurrentWeightSweep_260716")],
    "CASE valence": [Path("logs/case/compare_source_tent_oftta/260716_150157_CASEValence_FixedCurrentWeightSweep_260716")],
    "EmoWear arousal": [Path("logs/emowear/compare_source_tent_oftta/260716_150239_EmoWearArousal_FixedCurrentWeightSweep_260716")],
    "EmoWear valence": [
        Path("logs/emowear/compare_source_tent_oftta/260716_150616_EmoWearValence_FixedCurrentWeightSweepChunk1_260716"),
        Path("logs/emowear/compare_source_tent_oftta/260716_150641_EmoWearValence_FixedCurrentWeightSweepChunk2_260716"),
        Path("logs/emowear/compare_source_tent_oftta/260716_150703_EmoWearValence_FixedCurrentWeightSweepChunk3_260716"),
        Path("logs/emowear/compare_source_tent_oftta/260716_150728_EmoWearValence_FixedCurrentWeightSweepChunk4_260716"),
    ],
}


def markdown_table(frame):
    headers = list(frame.columns)
    rows = [[str(value) for value in row] for row in frame.to_numpy()]
    widths = [max(len(str(h)), *(len(row[i]) for row in rows)) for i, h in enumerate(headers)]
    text = "| " + " | ".join(str(h).ljust(widths[i]) for i, h in enumerate(headers)) + " |\n"
    text += "| " + " | ".join("-" * width for width in widths) + " |\n"
    for row in rows:
        text += "| " + " | ".join(value.ljust(widths[i]) for i, value in enumerate(row)) + " |\n"
    return text


def read_subjects(directories):
    tables = []
    for directory in directories:
        table = pd.read_csv(directory / "source_tent_oftta_comparison.csv")
        tables.append(table[~table["Subject"].isin(["Average", "Std"])])
    result = pd.concat(tables, ignore_index=True)
    if result["Subject"].duplicated().any():
        raise ValueError(f"Duplicate subjects across sweep chunks: {directories}")
    return result


def p_value(dynamic, fixed):
    if np.allclose(dynamic - fixed, 0.0):
        return 1.0
    return float(wilcoxon(dynamic, fixed, alternative="two-sided").pvalue)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="results/diagnostics")
    parser.add_argument("--figure_dir", default="figures/diagnostics")
    args = parser.parse_args()
    rows = []
    chart = {}
    for dataset, directories in RUNS.items():
        table = read_subjects(directories)
        dynamic = table[f"{DYNAMIC}_MacroF1"].to_numpy(float)
        chart[dataset] = {"dynamic": dynamic.mean(), "fixed": {}}
        for weight, method in FIXED.items():
            fixed = table[f"{method}_MacroF1"].to_numpy(float)
            chart[dataset]["fixed"][weight] = fixed.mean()
            rows.append({
                "dataset": dataset,
                "fixed_w_batch": weight,
                "n_subjects": len(table),
                "dynamic_mean": dynamic.mean(),
                "fixed_mean": fixed.mean(),
                "fixed_minus_dynamic": (fixed - dynamic).mean(),
                "wilcoxon_p_vs_dynamic": p_value(dynamic, fixed),
                "dynamic_wins": int((dynamic > fixed).sum()),
                "fixed_wins": int((fixed > dynamic).sum()),
                "ties": int(np.isclose(dynamic, fixed).sum()),
                "run_dirs": ";".join(str(path) for path in directories),
            })

    summary = pd.DataFrame(rows)
    output_dir = Path(args.output_dir)
    figure_dir = Path(args.figure_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "fixed_current_weight_sweep_cross_dataset.csv"
    summary.to_csv(csv_path, index=False)

    fig, axes = plt.subplots(1, len(chart), figsize=(16, 3.8), sharey=True)
    for axis, (dataset, values) in zip(axes, chart.items()):
        weights = np.asarray(sorted(values["fixed"]))
        scores = np.asarray([values["fixed"][weight] for weight in weights])
        axis.plot(weights, scores, marker="o", color="#2A6FBB", linewidth=2, label="Fixed")
        axis.axhline(values["dynamic"], color="#C23B22", linestyle="--", linewidth=2, label="Dynamic")
        axis.set_title(dataset)
        axis.set_xticks(weights)
        axis.set_xlabel(r"Fixed $w_b$")
        axis.grid(axis="y", linestyle="--", alpha=0.35)
    axes[0].set_ylabel("Subject-mean Macro-F1")
    axes[0].set_ylim(0.2, 0.75)
    axes[-1].legend(frameon=False, loc="lower left")
    fig.tight_layout()
    png_path = figure_dir / "fixed_current_weight_sweep_cross_dataset.png"
    pdf_path = figure_dir / "fixed_current_weight_sweep_cross_dataset.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)

    display = summary.drop(columns=["run_dirs"]).copy()
    for col in ["fixed_w_batch", "dynamic_mean", "fixed_mean", "fixed_minus_dynamic", "wilcoxon_p_vs_dynamic"]:
        display[col] = display[col].map(lambda value: f"{value:.4f}")
    md_path = output_dir / "fixed_current_weight_sweep_cross_dataset.md"
    with md_path.open("w", encoding="utf-8") as handle:
        handle.write("# Fixed Current-Weight Sweep Across Datasets\n\n")
        handle.write("All fixed conditions retain the gate-dependent source-to-EMA evidence update "
                     "and differ from Dynamic only in the direct current-batch weight.\n\n")
        handle.write(markdown_table(display))
        handle.write("\n\nWilcoxon p-values are exploratory, two-sided, subject-level, and uncorrected. "
                     "CASE uses the current initial-window-normalized pipeline; recording-level "
                     "winsorization remains a separate preprocessing limitation.\n")

    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    print(f"Wrote {png_path}")


if __name__ == "__main__":
    main()
