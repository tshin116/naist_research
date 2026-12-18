"""Generate protocol-aware TTA diagnostics from immutable experiment outputs.

Ground-truth labels are loaded only for post-hoc stream analysis and plotting.
They are never passed to an adaptation rule. Shuffled WESAD is treated only as
an order-randomized diagnostic control, not as a deployment evaluation.
"""

import math
import os
from pathlib import Path
import sys
from types import SimpleNamespace

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from config import load_yaml
from utils import get_data_module, get_target_dataset, set_seed


RESULTS = ROOT / "results" / "diagnostics"
FIGURES = ROOT / "figures" / "diagnostics"

TASKS = {
    "WESAD 3-class": {
        "cfg": "cfg/dataset/wesad_3class.yaml",
        "run": "logs/wesad/compare_source_tent_oftta/260703_080724_WESAD3class_PaperUnifiedAllMethods_260703",
        "representative": "S2",
    },
    "CASE arousal": {
        "cfg": "cfg/dataset/case_arousal.yaml",
        "run": "logs/case/compare_source_tent_oftta/260703_080750_CASEArousal_PaperUnifiedAllMethods_260703",
        "representative": "S1",
    },
    "CASE valence": {
        "cfg": "cfg/dataset/case_valence.yaml",
        "run": "logs/case/compare_source_tent_oftta/260703_080814_CASEValence_PaperUnifiedAllMethods_260703",
        "representative": "S1",
    },
    "EmoWear arousal": {
        "cfg": "cfg/dataset/emowear_arousal.yaml",
        "run": "logs/emowear/compare_source_tent_oftta/260703_080838_EmoWearArousal_PaperUnifiedAllMethods_260703",
        "representative": "01-9TZK",
    },
    "EmoWear valence": {
        "cfg": "cfg/dataset/emowear_valence.yaml",
        "run": "logs/emowear/compare_source_tent_oftta/260703_080921_EmoWearValence_PaperUnifiedAllMethods_260703",
        "representative": "01-9TZK",
    },
}

METHODS = {
    "Source": "Source",
    "Norm": "Norm",
    "Tent": "Tent",
    "OFTTA": "OFTTA",
    "TEMA": "TEMA",
    "DUA": "DUA",
    "NOTE": "NOTE",
    "DELTA": "DELTA",
    "Online Percentile Unsmoothed": "OnlinePercentileDynaMixBN",
    "Online Percentile Smoothed": "OnlinePercentileDynaMixBNSmoothed",
}

BATCH_RUNS = {
    8: "logs/wesad/compare_source_tent_oftta/260706_053110_WESAD3class_BatchSizeSensitivity_BS8_260706",
    16: "logs/wesad/compare_source_tent_oftta/260706_053137_WESAD3class_BatchSizeSensitivity_BS16_260706",
    32: "logs/wesad/compare_source_tent_oftta/260704_161926_WESAD3class_PaperAllMethods_B32_260704",
    64: TASKS["WESAD 3-class"]["run"],
    128: "logs/wesad/compare_source_tent_oftta/260706_053159_WESAD3class_BatchSizeSensitivity_BS128_260706",
}


def ensure_dirs():
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)


def merged_args(cfg_path, subject, batch_size=None, seed=42, stream_mode="original"):
    cfg = {}
    cfg.update(load_yaml(str(ROOT / "cfg/default.yaml")))
    cfg.update(load_yaml(str(ROOT / cfg_path)))
    cfg.update(load_yaml(str(ROOT / "cfg/algorithm/source.yaml")))
    cfg["target_domain"] = subject
    cfg["seed"] = seed
    cfg["stream_mode"] = stream_mode
    cfg["target_shuffle"] = stream_mode == "shuffle"
    if batch_size is not None:
        cfg["batch_size"] = batch_size
    return SimpleNamespace(**cfg)


def subjects_for(cfg_path):
    cfg = load_yaml(str(ROOT / cfg_path))
    args = merged_args(cfg_path, "unused")
    return cfg.get("subjects") or get_data_module(args).discover_subjects(
        os.path.abspath(cfg["dataset_dir"])
    )


def label_entropy(counts):
    counts = np.asarray(counts, dtype=float)
    probs = counts[counts > 0] / max(counts.sum(), 1.0)
    return float(-(probs * np.log(probs)).sum())


def stream_metrics(labels, batch_size, num_classes):
    labels = np.asarray(labels, dtype=int)
    batches = [labels[i : i + batch_size] for i in range(0, len(labels), batch_size)]
    counts = np.asarray(
        [np.bincount(batch, minlength=num_classes) for batch in batches], dtype=int
    )
    present = (counts > 0).sum(axis=1)
    entropies = np.asarray([label_entropy(row) for row in counts])
    transitions = int(np.sum(labels[1:] != labels[:-1])) if len(labels) > 1 else 0
    run_lengths = []
    if len(labels):
        start = 0
        for index in range(1, len(labels) + 1):
            if index == len(labels) or labels[index] != labels[start]:
                run_lengths.append(index - start)
                start = index
    row = {
        "num_windows": int(len(labels)),
        "num_batches": int(len(batches)),
        "batch_size": int(batch_size),
        "single_class_batch_ratio": float(np.mean(present == 1)),
        "mean_batch_label_entropy": float(entropies.mean()),
        "mean_classes_per_batch": float(present.mean()),
        "mean_ground_truth_run_length": float(np.mean(run_lengths)),
        "num_class_transitions": transitions,
    }
    total_counts = np.bincount(labels, minlength=num_classes)
    for class_index in range(num_classes):
        row[f"class_{class_index}_count"] = int(total_counts[class_index])
        row[f"class_{class_index}_ratio"] = float(
            total_counts[class_index] / max(len(labels), 1)
        )
    return row, counts


def save_figure(figure, stem, rect=None):
    figure.tight_layout(rect=rect)
    figure.savefig(FIGURES / f"{stem}.png", dpi=240, facecolor="white")
    figure.savefig(FIGURES / f"{stem}.pdf", facecolor="white")
    plt.close(figure)


def load_subject_metrics(run):
    frame = pd.read_csv(ROOT / run / "source_tent_oftta_comparison.csv")
    return frame[~frame["Subject"].isin(["Average", "Std"])].copy()


def load_diagnostics(run):
    return pd.read_csv(ROOT / run / "ema_tent_batch_diagnostics.csv")


def generate_stream_structure():
    subject_rows = []
    batch_matrices = {}
    batch_rows = []
    for task, spec in TASKS.items():
        cfg = load_yaml(str(ROOT / spec["cfg"]))
        for subject in subjects_for(spec["cfg"]):
            args = merged_args(spec["cfg"], subject)
            set_seed(args.seed)
            loader = get_target_dataset(args)
            labels = np.concatenate([y.numpy().reshape(-1) for _, y in loader]).astype(int)
            row, counts = stream_metrics(labels, args.batch_size, args.num_classes)
            subject_rows.append({"task": task, "subject": subject, **row})
            if subject == spec["representative"]:
                batch_matrices[task] = (subject, counts)
                for batch_index, batch_counts in enumerate(counts):
                    batch_total = max(int(batch_counts.sum()), 1)
                    batch_row = {
                        "task": task,
                        "subject": subject,
                        "batch_index": batch_index,
                        "batch_size_actual": int(batch_counts.sum()),
                    }
                    for class_index, count in enumerate(batch_counts):
                        batch_row[f"class_{class_index}_count"] = int(count)
                        batch_row[f"class_{class_index}_ratio"] = float(
                            count / batch_total
                        )
                    batch_rows.append(batch_row)

    by_subject = pd.DataFrame(subject_rows)
    by_subject.to_csv(RESULTS / "stream_structure_by_subject.csv", index=False)
    pd.DataFrame(batch_rows).to_csv(
        RESULTS / "batch_composition_by_batch.csv", index=False
    )
    numeric = [column for column in by_subject.columns if column not in {"task", "subject"}]
    summary = by_subject.groupby("task", sort=False)[numeric].mean().reset_index()
    summary.insert(1, "num_subjects", by_subject.groupby("task", sort=False).size().values)
    pooled = []
    for task, group in by_subject.groupby("task", sort=False):
        total_batches = group.num_batches.sum()
        pooled.append(
            {
                "task": task,
                "pooled_single_class_batch_ratio": float(
                    (group.single_class_batch_ratio * group.num_batches).sum()
                    / total_batches
                ),
                "pooled_mean_batch_label_entropy": float(
                    (group.mean_batch_label_entropy * group.num_batches).sum()
                    / total_batches
                ),
                "total_batches": int(total_batches),
            }
        )
    summary = summary.merge(pd.DataFrame(pooled), on="task", how="left")
    summary.to_csv(RESULTS / "stream_structure_summary.csv", index=False)

    lines = [
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r"Task & Windows & Batches & Single-class & Entropy & Classes/batch & Run length \\",
        r"\midrule",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"{row.task} & {row.num_windows:.1f} & {row.num_batches:.2f} & "
            f"{row.pooled_single_class_batch_ratio:.3f} & {row.pooled_mean_batch_label_entropy:.3f} & "
            f"{row.mean_classes_per_batch:.2f} & {row.mean_ground_truth_run_length:.1f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (RESULTS / "latex_stream_structure_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    filenames = {
        "WESAD 3-class": "batch_composition_wesad_3class",
        "CASE arousal": "batch_composition_case_arousal",
        "CASE valence": "batch_composition_case_valence",
        "EmoWear arousal": "batch_composition_emowear_arousal",
        "EmoWear valence": "batch_composition_emowear_valence",
    }
    for task, (subject, counts) in batch_matrices.items():
        ratios = counts / counts.sum(axis=1, keepdims=True)
        figure, axis = plt.subplots(figsize=(max(5.4, counts.shape[0] * 0.5), 2.5))
        image = axis.imshow(ratios.T, aspect="auto", vmin=0, vmax=1, cmap="viridis")
        axis.set_xlabel("Online batch index")
        axis.set_ylabel("Ground-truth class")
        axis.set_yticks(range(counts.shape[1]))
        axis.set_title(f"{task}: representative subject {subject}")
        figure.colorbar(image, ax=axis, label="Class proportion")
        save_figure(figure, filenames[task])
    return by_subject, summary


def diagnostic_structure(diag):
    class_cols = sorted(
        [
            column
            for column in diag.columns
            if column.startswith("true_class_") and column.endswith("_count")
        ],
        key=lambda value: int(value.split("_")[2]),
    )
    counts = diag[class_cols].fillna(0).to_numpy()
    present = (counts > 0).sum(axis=1)
    entropy = np.asarray([label_entropy(row) for row in counts])
    return float(np.mean(present == 1)), float(entropy.mean()), float(present.mean())


def generate_chrono_shuffle(structure_by_subject):
    chrono_run = TASKS["WESAD 3-class"]["run"]
    shuffle_dirs = sorted(
        (ROOT / "logs/wesad/compare_source_tent_oftta").glob(
            "260706_*_WESAD3class_ShuffledDiagnosticControl_Seed*_260706"
        )
    )
    if len(shuffle_dirs) != 5:
        raise RuntimeError(f"Expected five shuffled runs, found {len(shuffle_dirs)}")
    subject_rows = []
    runs = [("chronological", 42, ROOT / chrono_run)]
    for directory in shuffle_dirs:
        seed = int(directory.name.split("Seed")[1].split("_")[0])
        runs.append(("shuffled_diagnostic_control", seed, directory))

    source_by_subject = {}
    for stream, seed, directory in runs:
        perf = pd.read_csv(directory / "source_tent_oftta_comparison.csv")
        perf = perf[~perf.Subject.isin(["Average", "Std"])]
        diag = pd.read_csv(directory / "ema_tent_batch_diagnostics.csv")
        for _, row in perf.iterrows():
            subject = row.Subject
            source = float(row.Source_MacroF1)
            source_by_subject[(stream, seed, subject)] = source
            structure_diag = diag[
                (diag.Subject == subject)
                & (diag.Method == "OnlinePercentileDynaMixBNSmoothed")
            ]
            single, entropy, classes = diagnostic_structure(structure_diag)
            for display, prefix in METHODS.items():
                column = f"{prefix}_MacroF1"
                if column not in row:
                    continue
                macro = float(row[column])
                subject_rows.append(
                    {
                        "stream": stream,
                        "seed": seed,
                        "subject": subject,
                        "method": display,
                        "macro_f1": macro,
                        "source_macro_f1": source,
                        "delta_vs_source": macro - source,
                        "negative_adaptation": int(macro < source - 1e-12),
                        "single_class_batch_ratio": single,
                        "mean_batch_label_entropy": entropy,
                        "mean_classes_per_batch": classes,
                    }
                )
    subjects = pd.DataFrame(subject_rows)
    subjects.to_csv(RESULTS / "wesad_chronological_vs_shuffled_subjects.csv", index=False)
    summary = (
        subjects.groupby(["stream", "method"], sort=False)
        .agg(
            macro_f1_mean=("macro_f1", "mean"),
            macro_f1_std_subject_seed=("macro_f1", "std"),
            delta_vs_source=("delta_vs_source", "mean"),
            negative_adaptation_rate=("negative_adaptation", "mean"),
            single_class_batch_ratio=("single_class_batch_ratio", "mean"),
            mean_batch_label_entropy=("mean_batch_label_entropy", "mean"),
        )
        .reset_index()
    )
    seed_means = (
        subjects.groupby(["stream", "seed", "method"], sort=False).macro_f1.mean().reset_index()
    )
    seed_stats = (
        seed_means.groupby(["stream", "method"], sort=False)
        .macro_f1.agg(["mean", "std"])
        .reset_index()
        .rename(
            columns={
                "mean": "macro_f1_mean_across_seeds",
                "std": "macro_f1_std_across_seeds",
            }
        )
    )
    summary = summary.merge(seed_stats, on=["stream", "method"], how="left")
    summary.to_csv(RESULTS / "wesad_chronological_vs_shuffled.csv", index=False)

    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Method & Chronological & Shuffled control & $\Delta$ vs Source (chrono.) & Negative adaptation \\",
        r"\midrule",
    ]
    for method in METHODS:
        chrono = summary[(summary.stream == "chronological") & (summary.method == method)].iloc[0]
        shuffled = summary[
            (summary.stream == "shuffled_diagnostic_control") & (summary.method == method)
        ].iloc[0]
        lines.append(
            f"{method} & {chrono.macro_f1_mean:.3f} & "
            f"{shuffled.macro_f1_mean:.3f} & {chrono.delta_vs_source:+.3f} & "
            f"{chrono.negative_adaptation_rate:.2f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (RESULTS / "latex_wesad_chrono_shuffle_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )

    figure, axis = plt.subplots(figsize=(8.8, 4.2))
    methods = list(METHODS)
    x = np.arange(len(methods))
    width = 0.38
    chrono_values = [
        summary[(summary.stream == "chronological") & (summary.method == method)]
        .iloc[0]
        .macro_f1_mean
        for method in methods
    ]
    shuffled_values = [
        summary[
            (summary.stream == "shuffled_diagnostic_control")
            & (summary.method == method)
        ]
        .iloc[0]
        .macro_f1_mean
        for method in methods
    ]
    axis.bar(x - width / 2, chrono_values, width, label="Chronological")
    axis.bar(
        x + width / 2,
        shuffled_values,
        width,
        label="Shuffled diagnostic control",
    )
    axis.set_xticks(x)
    axis.set_xticklabels(methods, rotation=35, ha="right")
    axis.set_ylabel("Macro-F1")
    axis.set_ylim(0, 0.85)
    axis.grid(axis="y", linestyle="--", alpha=0.35)
    axis.legend(frameon=False)
    save_figure(figure, "wesad_chronological_vs_shuffled_macro_f1")

    # S2 illustrates order randomization; labels are used only after evaluation.
    chrono_diag = load_diagnostics(chrono_run)
    chrono_s2 = chrono_diag[
        (chrono_diag.Subject == "S2")
        & (chrono_diag.Method == "OnlinePercentileDynaMixBNSmoothed")
    ]
    shuffled_diag = pd.read_csv(shuffle_dirs[0] / "ema_tent_batch_diagnostics.csv")
    shuffled_s2 = shuffled_diag[
        (shuffled_diag.Subject == "S2")
        & (shuffled_diag.Method == "OnlinePercentileDynaMixBNSmoothed")
    ]
    class_cols = ["true_class_0_ratio", "true_class_1_ratio", "true_class_2_ratio"]
    figure, axes = plt.subplots(
        2, 1, figsize=(7.2, 4.3), sharex=False, layout="constrained"
    )
    for axis, frame, title in [
        (axes[0], chrono_s2, "Chronological"),
        (axes[1], shuffled_s2, "Shuffled diagnostic control (seed 0)"),
    ]:
        image = axis.imshow(
            frame[class_cols].to_numpy().T,
            aspect="auto",
            vmin=0,
            vmax=1,
            cmap="viridis",
        )
        axis.set_yticks([0, 1, 2])
        axis.set_ylabel("Class")
        axis.set_title(title, fontsize=10)
    axes[-1].set_xlabel("Online batch index")
    figure.colorbar(image, ax=axes, label="Class proportion", fraction=0.025)
    stem = "wesad_chronological_vs_shuffled_batch_structure"
    figure.savefig(FIGURES / f"{stem}.png", dpi=240, facecolor="white")
    figure.savefig(FIGURES / f"{stem}.pdf", facecolor="white")
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(7.2, 2.8), layout="constrained")
    image = axis.imshow(
        shuffled_s2[class_cols].to_numpy().T,
        aspect="auto",
        vmin=0,
        vmax=1,
        cmap="viridis",
        interpolation="nearest",
    )
    axis.set_yticks([0, 1, 2])
    axis.set_ylabel("Class")
    axis.set_xlabel("Online batch index")
    axis.set_title("WESAD shuffled diagnostic control (S2, seed 0)", fontsize=11)
    figure.colorbar(image, ax=axis, label="Class proportion")
    stem = "wesad_shuffled_batch_structure"
    figure.savefig(FIGURES / f"{stem}.png", dpi=300, facecolor="white")
    figure.savefig(FIGURES / f"{stem}.pdf", facecolor="white")
    plt.close(figure)
    return subjects, summary


def generate_batch_size_sensitivity():
    rows = []
    selected = {
        "Source": "Source",
        "Norm": "Norm",
        "Tent": "Tent",
        "Online Percentile Smoothed": "OnlinePercentileDynaMixBNSmoothed",
        "Online Percentile Unsmoothed": "OnlinePercentileDynaMixBN",
    }
    for batch_size, run in BATCH_RUNS.items():
        perf = load_subject_metrics(run)
        diag = load_diagnostics(run)
        for _, subject_row in perf.iterrows():
            subject = subject_row.Subject
            d = diag[
                (diag.Subject == subject)
                & (diag.Method == "OnlinePercentileDynaMixBNSmoothed")
            ]
            single, entropy, classes = diagnostic_structure(d)
            source = float(subject_row.Source_MacroF1)
            for method, prefix in selected.items():
                macro = float(subject_row[f"{prefix}_MacroF1"])
                rows.append(
                    {
                        "batch_size": batch_size,
                        "subject": subject,
                        "method": method,
                        "macro_f1": macro,
                        "single_class_batch_ratio": single,
                        "mean_batch_label_entropy": entropy,
                        "mean_classes_per_batch": classes,
                        "negative_adaptation": int(macro < source - 1e-12),
                    }
                )
    subject_frame = pd.DataFrame(rows)
    summary = (
        subject_frame.groupby(["batch_size", "method"], sort=False)
        .agg(
            macro_f1=("macro_f1", "mean"),
            single_class_batch_ratio=("single_class_batch_ratio", "mean"),
            mean_batch_label_entropy=("mean_batch_label_entropy", "mean"),
            mean_classes_per_batch=("mean_classes_per_batch", "mean"),
            negative_adaptation_rate=("negative_adaptation", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(RESULTS / "wesad_batch_size_sensitivity.csv", index=False)

    structure = summary[summary.method == "Source"].sort_values("batch_size")
    figure, axis = plt.subplots(figsize=(5.5, 3.6))
    axis.plot(structure.batch_size, structure.single_class_batch_ratio, marker="o")
    axis.set_xlabel("Batch size")
    axis.set_ylabel("Single-class batch ratio")
    axis.set_xticks(sorted(BATCH_RUNS))
    axis.grid(linestyle="--", alpha=0.35)
    save_figure(figure, "wesad_batch_size_vs_single_class_ratio")

    figure, axis = plt.subplots(figsize=(6.3, 4.0))
    for method, group in summary.groupby("method", sort=False):
        group = group.sort_values("batch_size")
        axis.plot(group.batch_size, group.macro_f1, marker="o", label=method)
    axis.set_xlabel("Batch size")
    axis.set_ylabel("Macro-F1")
    axis.set_xticks(sorted(BATCH_RUNS))
    axis.grid(linestyle="--", alpha=0.35)
    axis.legend(frameon=False, fontsize=8)
    save_figure(figure, "wesad_batch_size_vs_macro_f1")

    figure, axes = plt.subplots(1, 2, figsize=(9.0, 3.7))
    axes[0].plot(
        structure.batch_size, structure.single_class_batch_ratio, marker="o", label="Single-class"
    )
    axes[0].plot(
        structure.batch_size, structure.mean_classes_per_batch, marker="s", label="Classes/batch"
    )
    axes[0].set_xlabel("Batch size")
    axes[0].set_title("Stream structure")
    axes[0].legend(frameon=False, fontsize=8)
    for method, group in summary.groupby("method", sort=False):
        group = group.sort_values("batch_size")
        axes[1].plot(group.batch_size, group.macro_f1, marker="o", label=method)
    axes[1].set_xlabel("Batch size")
    axes[1].set_ylabel("Macro-F1")
    axes[1].set_title("TTA performance")
    axes[1].legend(frameon=False, fontsize=7)
    for axis in axes:
        axis.set_xticks(sorted(BATCH_RUNS))
        axis.grid(linestyle="--", alpha=0.3)
    save_figure(figure, "wesad_batch_size_summary")
    return summary


def generate_norm_tent():
    rows = []
    summary_rows = []
    for task, spec in TASKS.items():
        perf = load_subject_metrics(spec["run"])
        for _, row in perf.iterrows():
            rows.append(
                {
                    "task": task,
                    "subject": row.Subject,
                    "source_macro_f1": row.Source_MacroF1,
                    "norm_macro_f1": row.Norm_MacroF1,
                    "tent_macro_f1": row.Tent_MacroF1,
                    "norm_minus_source": row.Norm_MacroF1 - row.Source_MacroF1,
                    "tent_minus_source": row.Tent_MacroF1 - row.Source_MacroF1,
                    "tent_minus_norm": row.Tent_MacroF1 - row.Norm_MacroF1,
                }
            )
        diff = perf.Tent_MacroF1 - perf.Norm_MacroF1
        try:
            p_value = float(wilcoxon(perf.Tent_MacroF1, perf.Norm_MacroF1).pvalue)
        except ValueError:
            p_value = 1.0
        summary_rows.append(
            {
                "task": task,
                "source_macro_f1": perf.Source_MacroF1.mean(),
                "norm_macro_f1": perf.Norm_MacroF1.mean(),
                "tent_macro_f1": perf.Tent_MacroF1.mean(),
                "norm_minus_source": (perf.Norm_MacroF1 - perf.Source_MacroF1).mean(),
                "tent_minus_source": (perf.Tent_MacroF1 - perf.Source_MacroF1).mean(),
                "tent_minus_norm": diff.mean(),
                "wilcoxon_tent_vs_norm_p": p_value,
            }
        )
    frame = pd.DataFrame(rows)
    summary = pd.DataFrame(summary_rows)
    # One requested CSV contains subject rows and explicit summary rows.
    output = pd.concat(
        [frame, summary.assign(subject="Average")], ignore_index=True, sort=False
    )
    output.to_csv(RESULTS / "norm_tent_decomposition.csv", index=False)

    wesad = frame[frame.task == "WESAD 3-class"]
    figure, axis = plt.subplots(figsize=(7.3, 3.8))
    x = np.arange(len(wesad))
    axis.bar(x - 0.2, wesad.norm_minus_source, 0.4, label="Norm - Source")
    axis.bar(x + 0.2, wesad.tent_minus_source, 0.4, label="Tent - Source")
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(x)
    axis.set_xticklabels(wesad.subject, rotation=45, ha="right")
    axis.set_ylabel("Subject-wise Macro-F1 delta")
    axis.legend(frameon=False)
    save_figure(figure, "norm_tent_subjectwise_delta_wesad")

    figure, axis = plt.subplots(figsize=(7.2, 3.7))
    x = np.arange(len(summary))
    axis.bar(x, summary.tent_minus_norm)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(x)
    axis.set_xticklabels(summary.task, rotation=25, ha="right")
    axis.set_ylabel("Tent - Norm Macro-F1")
    save_figure(figure, "norm_tent_delta_across_datasets")

    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Task & Source & Norm & Tent & Tent $-$ Norm \\",
        r"\midrule",
    ]
    for row in summary.itertuples(index=False):
        lines.append(
            f"{row.task} & {row.source_macro_f1:.3f} & {row.norm_macro_f1:.3f} & "
            f"{row.tent_macro_f1:.3f} & {row.tent_minus_norm:+.4f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (RESULTS / "latex_norm_tent_decomposition_table.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return frame, summary


def generate_bn_weights():
    run = TASKS["WESAD 3-class"]["run"]
    perf = load_subject_metrics(run)
    perf["gain"] = (
        perf.OnlinePercentileDynaMixBNSmoothed_MacroF1 - perf.Source_MacroF1
    )
    chosen = [
        perf.sort_values("gain", ascending=False).iloc[0].Subject,
        perf.sort_values("gain", ascending=False).iloc[1].Subject,
        perf.sort_values("gain").iloc[0].Subject,
    ]
    diag = load_diagnostics(run)
    logs = diag[
        (diag.Method == "OnlinePercentileDynaMixBNSmoothed")
        & (diag.Subject.isin(chosen))
    ].copy()
    class_count_cols = ["true_class_0_count", "true_class_1_count", "true_class_2_count"]
    logs["true_majority_class"] = logs[class_count_cols].to_numpy().argmax(axis=1)
    logs["macro_f1_gain_vs_source"] = logs.Subject.map(perf.set_index("Subject").gain)
    keep = [
        "Subject",
        "batch_index",
        "batch_size",
        "w_source",
        "w_ema",
        "w_batch",
        "diversity_norm",
        "gate_percentile_smoothed",
        "risk",
        "true_majority_class",
        "macro_f1_gain_vs_source",
    ]
    logs[keep].to_csv(RESULTS / "bn_mixing_weights_log.csv", index=False)
    for subject in chosen:
        frame = logs[logs.Subject == subject].sort_values("batch_index")
        figure, axis = plt.subplots(figsize=(6.5, 3.7))
        axis.plot(frame.batch_index, frame.w_source, marker="o", label="Source")
        axis.plot(frame.batch_index, frame.w_ema, marker="s", label="Target EMA")
        axis.plot(frame.batch_index, frame.w_batch, marker="^", label="Current batch")
        for _, row in frame.iterrows():
            axis.axvspan(
                row.batch_index - 0.5,
                row.batch_index + 0.5,
                color=["#d9f0d3", "#fee08b", "#d9d9d9"][int(row.true_majority_class)],
                alpha=0.16,
            )
        axis.set_xlabel("Online batch index")
        axis.set_ylabel("BN-statistics weight")
        axis.set_ylim(0, 1)
        axis.set_title(
            f"{subject}: Smoothed gain vs Source = {frame.macro_f1_gain_vs_source.iloc[0]:+.3f}"
        )
        axis.legend(frameon=False, ncol=3, fontsize=8)
        axis.grid(axis="y", linestyle="--", alpha=0.3)
        save_figure(figure, f"bn_mixing_weights_wesad_subject_{subject}")
    (RESULTS / "bn_mixing_weights_readme.md").write_text(
        "# BN Mixing Weight Diagnostics\n\n"
        f"Selected subjects: {', '.join(chosen)}. The first two have the largest "
        "Smoothed-vs-Source Macro-F1 gains and the last has the largest degradation. "
        "Ground-truth majority classes are used only as post-hoc plot backgrounds; "
        "the adaptation rule never receives them.\n",
        encoding="utf-8",
    )
    return logs


def generate_diversity_gain(structure_by_subject):
    perf_rows = []
    for task, spec in TASKS.items():
        perf = load_subject_metrics(spec["run"]).set_index("Subject")
        structure = structure_by_subject[structure_by_subject.task == task]
        for _, row in structure.iterrows():
            subject = row.subject
            source = perf.loc[subject, "Source_MacroF1"]
            for method, prefix in {
                "Norm": "Norm",
                "Tent": "Tent",
                "Online Percentile Smoothed": "OnlinePercentileDynaMixBNSmoothed",
            }.items():
                macro = perf.loc[subject, f"{prefix}_MacroF1"]
                perf_rows.append(
                    {
                        "task": task,
                        "subject": subject,
                        "method": method,
                        "single_class_batch_ratio": row.single_class_batch_ratio,
                        "mean_batch_label_entropy": row.mean_batch_label_entropy,
                        "source_macro_f1": source,
                        "method_macro_f1": macro,
                        "delta_macro_f1_vs_source": macro - source,
                        "delta_macro_f1_vs_norm": macro - perf.loc[subject, "Norm_MacroF1"],
                    }
                )
    frame = pd.DataFrame(perf_rows)
    frame.to_csv(RESULTS / "batch_diversity_vs_tta_gain.csv", index=False)
    colors = {
        "WESAD 3-class": "#d73027",
        "CASE arousal": "#4575b4",
        "CASE valence": "#74add1",
        "EmoWear arousal": "#1a9850",
        "EmoWear valence": "#66bd63",
    }
    for x_column, stem, xlabel in [
        ("mean_batch_label_entropy", "batch_entropy_vs_tta_gain", "Mean batch label entropy"),
        (
            "single_class_batch_ratio",
            "single_class_ratio_vs_tta_gain",
            "Single-class batch ratio",
        ),
    ]:
        figure, axes = plt.subplots(1, 3, figsize=(11.0, 3.5), sharey=True)
        for axis, method in zip(axes, ["Norm", "Tent", "Online Percentile Smoothed"]):
            subset = frame[frame.method == method]
            for task, group in subset.groupby("task", sort=False):
                axis.scatter(
                    group[x_column],
                    group.delta_macro_f1_vs_source,
                    s=22,
                    alpha=0.75,
                    color=colors[task],
                    label=task,
                )
            axis.axhline(0, color="black", linewidth=0.8)
            axis.set_title(method)
            axis.set_xlabel(xlabel)
            axis.grid(alpha=0.25)
        axes[0].set_ylabel("Macro-F1 delta vs Source")
        handles, labels = axes[-1].get_legend_handles_labels()
        figure.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=5,
            fontsize=8,
        )
        save_figure(figure, stem, rect=(0, 0.12, 1, 1))
    return frame


def generate_memory_probe():
    run = (
        "logs/wesad/compare_source_tent_oftta/"
        "260704_151057_WESAD3class_MinimalProbe_GammaBeta_LRSensitivity_260704"
    )
    perf = load_subject_metrics(run)
    current = "MinimalCurrentGBLR1e4"
    memory = "MinimalMemoryGBLR1e4"
    subject = pd.DataFrame(
        {
            "subject": perf.Subject,
            "current_macro_f1": perf[f"{current}_MacroF1"],
            "memory_macro_f1": perf[f"{memory}_MacroF1"],
        }
    )
    subject["memory_minus_current"] = (
        subject.memory_macro_f1 - subject.current_macro_f1
    )
    diag = load_diagnostics(run)
    composition_rows = []
    for display, method in [("Current", current), ("Balanced replay", memory)]:
        frame = diag[diag.Method == method]
        classes = frame.replay_available_classes
        composition_rows.append(
            {
                "method": display,
                "mean_replay_classes": classes.mean(),
                "one_class_ratio": (classes == 1).mean(),
                "two_class_ratio": (classes == 2).mean(),
                "three_class_ratio": (classes == 3).mean(),
            }
        )
    composition = pd.DataFrame(composition_rows)
    composition.to_csv(
        RESULTS / "memory_probe_composition_summary.csv", index=False
    )
    subject.assign(record_type="subject").to_csv(
        RESULTS / "memory_probe_subjectwise.csv", index=False
    )

    figure, axis = plt.subplots(figsize=(5.5, 3.6))
    x = np.arange(2)
    bottom = np.zeros(2)
    for column, label, color in [
        ("one_class_ratio", "1 class", "#d73027"),
        ("two_class_ratio", "2 classes", "#fee08b"),
        ("three_class_ratio", "3 classes", "#1a9850"),
    ]:
        values = composition[column].to_numpy()
        axis.bar(x, values, bottom=bottom, label=label, color=color)
        bottom += values
    axis.set_xticks(x)
    axis.set_xticklabels(composition.method)
    axis.set_ylabel("Proportion of adaptation batches")
    axis.legend(frameon=False)
    save_figure(figure, "memory_probe_composition_change")

    figure, axis = plt.subplots(figsize=(7.0, 3.5))
    axis.bar(np.arange(len(subject)), subject.memory_minus_current)
    axis.axhline(0, color="black", linewidth=0.8)
    axis.set_xticks(np.arange(len(subject)))
    axis.set_xticklabels(subject.subject, rotation=45, ha="right")
    axis.set_ylabel("Replay - Current Macro-F1")
    save_figure(figure, "memory_probe_f1_delta")

    lines = [
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Update batch & Mean classes & 1-class & 2-class & 3-class \\",
        r"\midrule",
    ]
    for row in composition.itertuples(index=False):
        lines.append(
            f"{row.method} & {row.mean_replay_classes:.2f} & {row.one_class_ratio:.3f} & "
            f"{row.two_class_ratio:.3f} & {row.three_class_ratio:.3f} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{tabular}"])
    (RESULTS / "latex_memory_probe_diagnostics.tex").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    return subject, composition


def write_captions_and_readme():
    captions = """# Figure Caption Candidates

## Batch-composition heatmaps
Ground-truth class proportions in chronological online test batches for a representative subject. Ground-truth labels are used only for post-hoc visualization and are never exposed to adaptation. WESAD exhibits long block-like class structure, whereas CASE and EmoWear provide contrastive stream compositions.

## WESAD chronological vs shuffled
Macro-F1 under the main chronological evaluation and an order-randomized shuffled diagnostic control. We do not regard shuffled WESAD as a realistic online deployment setting; it is used only to isolate the effect of temporal ordering and batch composition.

## WESAD batch-size sensitivity
Effect of online batch size on WESAD 3-class stream composition and Macro-F1. Larger batches reduce but do not necessarily eliminate class-homogeneous batches generated by the block protocol.

## Norm vs Tent decomposition
Subject-wise and cross-dataset Macro-F1 differences between Source, current-batch normalization (Norm), and Tent. The small Tent-minus-Norm differences isolate the limited additional contribution of affine entropy updates.

## BN mixing weights
Source, target-EMA, and current-batch BN-statistics weights over the chronological WESAD stream. Background colors indicate post-hoc ground-truth majority classes and are not used by adaptation.

## Batch diversity vs TTA gain
Association between post-hoc batch diversity and subject-wise Macro-F1 gain over Source. Points denote target subjects and colors denote dataset/tasks.

## Memory probe
Pseudo-class composition and subject-wise Macro-F1 effect of current-batch versus balanced-replay adaptation. Replay changes update-batch composition, but this change does not produce a consistent performance gain.
"""
    (RESULTS / "figure_captions.md").write_text(captions, encoding="utf-8")
    readme = """# Protocol-aware TTA Diagnostics

## Scope

All main evaluations use chronological LOSO streams. WESAD shuffled streams are
not realistic deployment evaluations; they are order-randomized diagnostic
controls only. Ground-truth labels are used solely for post-hoc stream analysis,
figures, and evaluation, never for adaptation.

CASE and EmoWear currently fit subject-wise normalization using each target
recording in full. Their adaptation rules are online and label-free, but their
preprocessing is not end-to-end causal.

## Generate all diagnostics

```bash
python scripts/diagnostics/generate_protocol_tta_diagnostics.py
```

## Additional experiment commands

Shuffled WESAD 3-class diagnostic control:

```bash
for seed in 0 1 2 3 4; do
  python compare_source_tent_oftta.py --dataset_cfg cfg/dataset/wesad_3class.yaml \\
    --resume ckpt_3class --stream_mode shuffle --seed "$seed" \\
    --methods source norm tent oftta tema dua note delta \\
      online_percentile_dynamix_bn online_percentile_dynamix_bn_smoothed \\
    --run_name "WESAD3class_ShuffledDiagnosticControl_Seed${seed}_260706"
done
```

Batch-size sensitivity:

```bash
for bs in 8 16 128; do
  python compare_source_tent_oftta.py --dataset_cfg cfg/dataset/wesad_3class.yaml \\
    --resume ckpt_3class --batch_size "$bs" --seed 42 \\
    --methods source norm tent online_percentile_dynamix_bn_smoothed \\
      online_percentile_dynamix_bn \\
    --run_name "WESAD3class_BatchSizeSensitivity_BS${bs}_260706"
done
```

Batch sizes 32 and 64 are read from existing unified runs. All final incomplete
batches are retained.
"""
    (RESULTS / "README.md").write_text(readme, encoding="utf-8")


def write_settings():
    rows = []
    for task, spec in TASKS.items():
        cfg = load_yaml(str(ROOT / spec["cfg"]))
        rows.append(
            {
                "analysis": "chronological unified comparison",
                "task": task,
                "dataset_config": spec["cfg"],
                "result_run": spec["run"],
                "batch_size": cfg.get("batch_size", 64),
                "seed": 42,
                "stream_order": "chronological",
                "role": "main evaluation",
            }
        )
    for batch_size, run in BATCH_RUNS.items():
        rows.append(
            {
                "analysis": "WESAD batch-size sensitivity",
                "task": "WESAD 3-class",
                "dataset_config": "cfg/dataset/wesad_3class.yaml",
                "result_run": run,
                "batch_size": batch_size,
                "seed": 42,
                "stream_order": "chronological",
                "role": "diagnostic sensitivity analysis",
            }
        )
    shuffled_runs = {
        0: "260706_052820_WESAD3class_ShuffledDiagnosticControl_Seed0_260706",
        1: "260706_052841_WESAD3class_ShuffledDiagnosticControl_Seed1_260706",
        2: "260706_052900_WESAD3class_ShuffledDiagnosticControl_Seed2_260706",
        3: "260706_052918_WESAD3class_ShuffledDiagnosticControl_Seed3_260706",
        4: "260706_052938_WESAD3class_ShuffledDiagnosticControl_Seed4_260706",
    }
    for seed, run_name in shuffled_runs.items():
        rows.append(
            {
                "analysis": "WESAD order-randomized control",
                "task": "WESAD 3-class",
                "dataset_config": "cfg/dataset/wesad_3class.yaml",
                "result_run": (
                    "logs/wesad/compare_source_tent_oftta/"
                    f"{run_name}"
                ),
                "batch_size": 64,
                "seed": seed,
                "stream_order": "within-subject shuffled",
                "role": "diagnostic control, not deployment evaluation",
            }
        )
    rows.append(
        {
            "analysis": "minimal memory probe",
            "task": "WESAD 3-class",
            "dataset_config": "cfg/dataset/wesad_3class.yaml",
            "result_run": (
                "logs/wesad/compare_source_tent_oftta/"
                "260704_151057_WESAD3class_MinimalProbe_GammaBeta_LRSensitivity_260704"
            ),
            "batch_size": 64,
            "seed": 42,
            "stream_order": "chronological",
            "role": "diagnostic probe",
        }
    )
    pd.DataFrame(rows).to_csv(RESULTS / "analysis_settings.csv", index=False)


def main():
    os.chdir(ROOT)
    ensure_dirs()
    structure_by_subject, _ = generate_stream_structure()
    generate_chrono_shuffle(structure_by_subject)
    generate_batch_size_sensitivity()
    generate_norm_tent()
    generate_bn_weights()
    generate_diversity_gain(structure_by_subject)
    generate_memory_probe()
    write_captions_and_readme()
    write_settings()
    print(f"Results: {RESULTS}")
    print(f"Figures: {FIGURES}")


if __name__ == "__main__":
    main()
