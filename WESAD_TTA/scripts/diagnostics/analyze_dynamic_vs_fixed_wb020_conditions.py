"""Summarize Dynamic versus fixed-w_b=0.2 across WESAD conditions."""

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
BATCH_RUNS = {
    8: "260716_143145_WESAD3class_DynamicVsFixedWB020_B8_260716",
    16: "260716_143220_WESAD3class_DynamicVsFixedWB020_B16_260716",
    32: "260716_143259_WESAD3class_DynamicVsFixedWB020_B32_260716",
    64: "260716_140220_WESAD3class_FixedCurrentWeightSweep_260716",
    128: "260716_143323_WESAD3class_DynamicVsFixedWB020_B128_260716",
}
SHUFFLE_RUNS = [
    f"260716_{time}_WESAD3class_DynamicVsFixedWB020_ShuffleSeed{seed}_260716"
    for seed, time in enumerate(["143349", "143421", "143459", "143533", "143555"])
]


def markdown_table(frame):
    headers = list(frame.columns)
    rows = [[str(value) for value in row] for row in frame.to_numpy()]
    widths = [max(len(str(head)), *(len(row[i]) for row in rows)) for i, head in enumerate(headers)]
    result = "| " + " | ".join(str(head).ljust(widths[i]) for i, head in enumerate(headers)) + " |\n"
    result += "| " + " | ".join("-" * width for width in widths) + " |\n"
    for row in rows:
        result += "| " + " | ".join(value.ljust(widths[i]) for i, value in enumerate(row)) + " |\n"
    return result


def read_subject_rows(root, run_name):
    table = pd.read_csv(root / run_name / "source_tent_oftta_comparison.csv")
    return table[~table["Subject"].isin(["Average", "Std"])].copy()


def paired_p(dynamic, fixed):
    if np.allclose(dynamic - fixed, 0.0):
        return 1.0
    return float(wilcoxon(dynamic, fixed, alternative="two-sided").pvalue)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="logs/wesad/compare_source_tent_oftta")
    parser.add_argument("--output_dir", default="results/diagnostics")
    parser.add_argument("--figure_dir", default="figures/diagnostics")
    args = parser.parse_args()

    root = Path(args.root)
    rows = []
    batch_plot = []
    for batch_size, run_name in BATCH_RUNS.items():
        data = read_subject_rows(root, run_name)
        dynamic = data[f"{DYNAMIC}_MacroF1"].to_numpy(float)
        fixed = data[f"{FIXED}_MacroF1"].to_numpy(float)
        rows.append({
            "condition": "chronological",
            "batch_size": batch_size,
            "n_subjects": len(data),
            "n_shuffle_seeds": 1,
            "dynamic_mean": dynamic.mean(),
            "dynamic_sd": dynamic.std(ddof=0),
            "fixed_mean": fixed.mean(),
            "fixed_sd": fixed.std(ddof=0),
            "fixed_minus_dynamic": (fixed - dynamic).mean(),
            "wilcoxon_p": paired_p(dynamic, fixed),
            "dynamic_wins": int((dynamic > fixed).sum()),
            "fixed_wins": int((fixed > dynamic).sum()),
            "ties": int(np.isclose(dynamic, fixed).sum()),
            "run_names": run_name,
        })
        batch_plot.append((batch_size, dynamic.mean(), fixed.mean()))

    per_seed = []
    shuffle_subject_rows = []
    for seed, run_name in enumerate(SHUFFLE_RUNS):
        data = read_subject_rows(root, run_name)
        dynamic = data[f"{DYNAMIC}_MacroF1"].to_numpy(float)
        fixed = data[f"{FIXED}_MacroF1"].to_numpy(float)
        per_seed.append((dynamic.mean(), fixed.mean()))
        shuffle_subject_rows.append(data[["Subject", f"{DYNAMIC}_MacroF1", f"{FIXED}_MacroF1"]])

    merged = pd.concat(shuffle_subject_rows).groupby("Subject", as_index=False).mean(numeric_only=True)
    dynamic = merged[f"{DYNAMIC}_MacroF1"].to_numpy(float)
    fixed = merged[f"{FIXED}_MacroF1"].to_numpy(float)
    rows.append({
        "condition": "shuffled diagnostic control",
        "batch_size": 64,
        "n_subjects": len(merged),
        "n_shuffle_seeds": len(SHUFFLE_RUNS),
        "dynamic_mean": dynamic.mean(),
        "dynamic_sd": dynamic.std(ddof=0),
        "fixed_mean": fixed.mean(),
        "fixed_sd": fixed.std(ddof=0),
        "fixed_minus_dynamic": (fixed - dynamic).mean(),
        "wilcoxon_p": paired_p(dynamic, fixed),
        "dynamic_wins": int((dynamic > fixed).sum()),
        "fixed_wins": int((fixed > dynamic).sum()),
        "ties": int(np.isclose(dynamic, fixed).sum()),
        "run_names": ";".join(SHUFFLE_RUNS),
    })

    summary = pd.DataFrame(rows)
    output_dir = Path(args.output_dir)
    figure_dir = Path(args.figure_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "wesad_dynamic_vs_fixed_wb020_conditions.csv"
    summary.to_csv(csv_path, index=False)

    fig, (ax_batch, ax_shuffle) = plt.subplots(1, 2, figsize=(10.2, 4.1), gridspec_kw={"width_ratios": [1.6, 1]})
    batch_x = np.array([item[0] for item in batch_plot])
    dynamic_y = np.array([item[1] for item in batch_plot])
    fixed_y = np.array([item[2] for item in batch_plot])
    ax_batch.plot(batch_x, dynamic_y, marker="o", linewidth=2, color="#C23B22", label="Dynamic")
    ax_batch.plot(batch_x, fixed_y, marker="s", linewidth=2, color="#2A6FBB", label=r"Fixed $w_b=0.2$")
    ax_batch.set_xlabel("Batch size")
    ax_batch.set_ylabel("Subject-mean Macro-F1")
    ax_batch.set_xticks(batch_x)
    ax_batch.set_ylim(0.45, 0.70)
    ax_batch.grid(axis="y", linestyle="--", alpha=0.35)
    ax_batch.legend(frameon=False, fontsize=9)
    ax_batch.set_title("Chronological WESAD")

    seed_values = np.asarray(per_seed)
    means = seed_values.mean(axis=0)
    stds = seed_values.std(axis=0, ddof=0)
    ax_shuffle.bar([0, 1], means, yerr=stds, capsize=5, color=["#C23B22", "#2A6FBB"])
    ax_shuffle.set_xticks([0, 1], ["Dynamic", r"Fixed $w_b=0.2$"])
    ax_shuffle.set_ylabel("Mean Macro-F1 over subjects")
    ax_shuffle.set_ylim(0.45, 0.70)
    ax_shuffle.grid(axis="y", linestyle="--", alpha=0.35)
    ax_shuffle.set_title("Shuffled diagnostic control\n(5 seeds)")
    fig.tight_layout()
    png_path = figure_dir / "wesad_dynamic_vs_fixed_wb020_conditions.png"
    pdf_path = figure_dir / "wesad_dynamic_vs_fixed_wb020_conditions.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)

    display = summary.copy()
    for col in ["dynamic_mean", "dynamic_sd", "fixed_mean", "fixed_sd", "fixed_minus_dynamic", "wilcoxon_p"]:
        display[col] = display[col].map(lambda value: f"{value:.4f}")
    md_path = output_dir / "wesad_dynamic_vs_fixed_wb020_conditions.md"
    with md_path.open("w", encoding="utf-8") as handle:
        handle.write("# Dynamic vs Fixed Current Weight Across WESAD Conditions\n\n")
        handle.write("The fixed control uses `w_b=0.2` while preserving `N_t += M g_t`, "
                     "the source/EMA allocation, and target EMA updates. Shuffle values are "
                     "subject means after averaging each subject over five order-randomization seeds.\n\n")
        handle.write(markdown_table(display.drop(columns=["run_names"])))
        handle.write("\n\nWilcoxon p-values are exploratory, two-sided paired tests over subjects.\n")

    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    print(f"Wrote {png_path}")


if __name__ == "__main__":
    main()
