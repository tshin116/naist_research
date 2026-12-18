"""Summarize Dynamic versus fixed-w_b=0.2 across datasets."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


DYNAMIC = "OnlinePercentileDynaMixBNSmoothed"
FIXED = "FixedWB020PreserveEMA"
RUNS = {
    "WESAD 3-class": Path("logs/wesad/compare_source_tent_oftta/260716_140220_WESAD3class_FixedCurrentWeightSweep_260716"),
    "CASE arousal": Path("logs/case/compare_source_tent_oftta/260716_145313_CASEArousal_DynamicVsFixedWB020_260716"),
    "CASE valence": Path("logs/case/compare_source_tent_oftta/260716_145337_CASEValence_DynamicVsFixedWB020_260716"),
    "EmoWear arousal": Path("logs/emowear/compare_source_tent_oftta/260716_145400_EmoWearArousal_DynamicVsFixedWB020_260716"),
    "EmoWear valence": Path("logs/emowear/compare_source_tent_oftta/260716_145429_EmoWearValence_DynamicVsFixedWB020_260716"),
}


def markdown_table(frame):
    headers = list(frame.columns)
    rows = [[str(value) for value in row] for row in frame.to_numpy()]
    widths = [max(len(str(head)), *(len(row[i]) for row in rows)) for i, head in enumerate(headers)]
    text = "| " + " | ".join(str(head).ljust(widths[i]) for i, head in enumerate(headers)) + " |\n"
    text += "| " + " | ".join("-" * width for width in widths) + " |\n"
    for row in rows:
        text += "| " + " | ".join(value.ljust(widths[i]) for i, value in enumerate(row)) + " |\n"
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="results/diagnostics")
    parser.add_argument("--figure_dir", default="figures/diagnostics")
    args = parser.parse_args()
    rows = []
    chart = []
    for dataset, directory in RUNS.items():
        table = pd.read_csv(directory / "source_tent_oftta_comparison.csv")
        table = table[~table["Subject"].isin(["Average", "Std"])].copy()
        dynamic = table[f"{DYNAMIC}_MacroF1"].to_numpy(float)
        fixed = table[f"{FIXED}_MacroF1"].to_numpy(float)
        difference = fixed - dynamic
        p_value = 1.0 if np.allclose(difference, 0.0) else float(wilcoxon(fixed, dynamic).pvalue)
        rows.append({
            "dataset": dataset,
            "n_subjects": len(table),
            "dynamic_mean": dynamic.mean(),
            "dynamic_sd": dynamic.std(ddof=0),
            "fixed_mean": fixed.mean(),
            "fixed_sd": fixed.std(ddof=0),
            "fixed_minus_dynamic": difference.mean(),
            "wilcoxon_p": p_value,
            "dynamic_wins": int((dynamic > fixed).sum()),
            "fixed_wins": int((fixed > dynamic).sum()),
            "ties": int(np.isclose(dynamic, fixed).sum()),
            "result_dir": str(directory),
        })
        chart.append((dataset, dynamic.mean(), dynamic.std(ddof=0), fixed.mean(), fixed.std(ddof=0)))

    summary = pd.DataFrame(rows)
    output_dir = Path(args.output_dir)
    figure_dir = Path(args.figure_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "dynamic_vs_fixed_wb020_cross_dataset.csv"
    summary.to_csv(csv_path, index=False)

    labels = [item[0] for item in chart]
    x = np.arange(len(chart))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9.4, 4.6))
    ax.bar(x - width / 2, [item[1] for item in chart], width, yerr=[item[2] for item in chart], capsize=4,
           color="#C23B22", label="Dynamic")
    ax.bar(x + width / 2, [item[3] for item in chart], width, yerr=[item[4] for item in chart], capsize=4,
           color="#2A6FBB", label=r"Fixed $w_b=0.2$")
    ax.set_xticks(x, labels, rotation=18, ha="right")
    ax.set_ylabel("Subject-mean Macro-F1")
    ax.set_ylim(0.0, 0.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    png_path = figure_dir / "dynamic_vs_fixed_wb020_cross_dataset.png"
    pdf_path = figure_dir / "dynamic_vs_fixed_wb020_cross_dataset.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)

    display = summary.drop(columns=["result_dir"]).copy()
    for col in ["dynamic_mean", "dynamic_sd", "fixed_mean", "fixed_sd", "fixed_minus_dynamic", "wilcoxon_p"]:
        display[col] = display[col].map(lambda value: f"{value:.4f}")
    md_path = output_dir / "dynamic_vs_fixed_wb020_cross_dataset.md"
    with md_path.open("w", encoding="utf-8") as handle:
        handle.write("# Dynamic vs Fixed Current Weight Across Datasets\n\n")
        handle.write("The fixed control sets only the direct current-batch weight to `w_b=0.2`; "
                     "it preserves the gate-dependent source-to-EMA evidence schedule.\n\n")
        handle.write(markdown_table(display))
        handle.write("\n\nTwo-sided paired Wilcoxon p-values are exploratory and uncorrected. "
                     "CASE results use the current initial-window normalization pipeline; its "
                     "recording-level winsorization limitation remains separate.\n")

    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    print(f"Wrote {png_path}")


if __name__ == "__main__":
    main()
