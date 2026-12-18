"""Analyze the WESAD fixed-current-weight sweep for Online Percentile BN Mixing."""

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


DYNAMIC = "OnlinePercentileDynaMixBNSmoothed"
FIXED_METHODS = {
    0.0: "FixedWB000PreserveEMA",
    0.2: "FixedWB020PreserveEMA",
    0.4: "FixedWB040PreserveEMA",
    0.6: "FixedWB060PreserveEMA",
    0.8: "FixedWB080PreserveEMA",
    1.0: "FixedWB100PreserveEMA",
}


def dataframe_to_markdown(frame):
    headers = list(frame.columns)
    rows = [[str(value) for value in row] for row in frame.to_numpy()]
    widths = [
        max(len(str(header)), *(len(row[index]) for row in rows))
        for index, header in enumerate(headers)
    ]
    header = "| " + " | ".join(
        str(name).ljust(widths[index]) for index, name in enumerate(headers)
    ) + " |\n"
    separator = "| " + " | ".join("-" * width for width in widths) + " |\n"
    body = "".join(
        "| " + " | ".join(value.ljust(widths[index]) for index, value in enumerate(row)) + " |\n"
        for row in rows
    )
    return header + separator + body


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", required=True)
    parser.add_argument("--output_dir", default="results/diagnostics")
    parser.add_argument("--figure_dir", default="figures/diagnostics")
    return parser.parse_args()


def paired_wilcoxon(reference, candidate):
    difference = candidate - reference
    if np.allclose(difference, 0.0):
        return 1.0
    return float(wilcoxon(candidate, reference, alternative="two-sided").pvalue)


def main():
    args = parse_args()
    result_dir = Path(args.result_dir)
    table = pd.read_csv(result_dir / "source_tent_oftta_comparison.csv")
    subjects = table[~table["Subject"].isin(["Average", "Std"])].copy()
    diagnostics = pd.read_csv(result_dir / "ema_tent_batch_diagnostics.csv")

    dynamic_values = subjects[f"{DYNAMIC}_MacroF1"].to_numpy(dtype=float)
    rows = []
    for weight, method in FIXED_METHODS.items():
        values = subjects[f"{method}_MacroF1"].to_numpy(dtype=float)
        subset = diagnostics[diagnostics["Method"] == method]
        modes = sorted(set(subset["fixed_ema_evidence_mode"].dropna().astype(str)))
        rows.append(
            {
                "fixed_w_batch": weight,
                "method": method,
                "mean_macro_f1": float(values.mean()),
                "std_macro_f1": float(values.std(ddof=0)),
                "delta_vs_dynamic": float((values - dynamic_values).mean()),
                "dynamic_wins": int((dynamic_values > values).sum()),
                "fixed_wins": int((values > dynamic_values).sum()),
                "ties": int(np.isclose(dynamic_values, values).sum()),
                "wilcoxon_p_vs_dynamic": paired_wilcoxon(dynamic_values, values),
                "mean_w_source": float(subset["w_source"].mean()),
                "mean_w_ema": float(subset["w_ema"].mean()),
                "mean_w_batch": float(subset["w_batch"].mean()),
                "fixed_ema_evidence_mode": ",".join(modes),
            }
        )

    summary = pd.DataFrame(rows).sort_values("fixed_w_batch")
    output_dir = Path(args.output_dir)
    figure_dir = Path(args.figure_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "wesad_fixed_current_weight_sweep.csv"
    summary.to_csv(csv_path, index=False)

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    x = summary["fixed_w_batch"].to_numpy()
    y = summary["mean_macro_f1"].to_numpy()
    err = summary["std_macro_f1"].to_numpy()
    ax.errorbar(x, y, yerr=err, marker="o", linewidth=2, capsize=4,
                color="#2A6FBB", label="Fixed current-statistics weight")
    dynamic_mean = float(dynamic_values.mean())
    dynamic_std = float(dynamic_values.std(ddof=0))
    ax.axhline(dynamic_mean, color="#C23B22", linestyle="--", linewidth=2,
               label=f"Dynamic mixing ({dynamic_mean:.3f})")
    ax.fill_between([x.min(), x.max()], dynamic_mean - dynamic_std,
                    dynamic_mean + dynamic_std, color="#C23B22", alpha=0.12)
    ax.set_xlabel(r"Fixed current-batch BN weight $w_b$")
    ax.set_ylabel("Subject-mean Macro-F1")
    ax.set_xticks(x)
    ax.set_ylim(0.0, 0.8)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False)
    fig.tight_layout()
    png_path = figure_dir / "wesad_fixed_current_weight_sweep.png"
    pdf_path = figure_dir / "wesad_fixed_current_weight_sweep.pdf"
    fig.savefig(png_path, dpi=300)
    fig.savefig(pdf_path)
    plt.close(fig)

    md_path = output_dir / "wesad_fixed_current_weight_sweep.md"
    display = summary.copy()
    for column in [
        "fixed_w_batch", "mean_macro_f1", "std_macro_f1", "delta_vs_dynamic",
        "wilcoxon_p_vs_dynamic", "mean_w_source", "mean_w_ema", "mean_w_batch",
    ]:
        display[column] = display[column].map(lambda value: f"{value:.4f}")
    with md_path.open("w", encoding="utf-8") as handle:
        handle.write("# WESAD 3-class Fixed Current-Weight Sweep\n\n")
        handle.write("This diagnostic fixes only the direct current-batch BN weight. "
                     "It preserves the dynamic evidence update `N_t += M g_t`, "
                     "the resulting source/EMA allocation, target-EMA updates, checkpoints, "
                     "batch size 64, and chronological target order.\n\n")
        handle.write(f"Dynamic reference: `{dynamic_mean:.4f} +/- {dynamic_std:.4f}` "
                     "(subject mean +/- population SD).\n\n")
        handle.write(dataframe_to_markdown(display))
        handle.write("\n\n")
        handle.write("`w_b=1` uses only current-batch BN statistics; `w_b=0` uses "
                     "source/EMA statistics only, while preserving gate-dependent EMA evidence. "
                     "The Wilcoxon p-values are uncorrected exploratory paired tests.\n")

    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")
    print(f"Wrote {png_path}")


if __name__ == "__main__":
    main()
