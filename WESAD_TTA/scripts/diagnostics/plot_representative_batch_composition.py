"""Plot representative chronological batch compositions for each task.

Ground-truth labels are used only for post-hoc visualization. A representative
subject is selected deterministically as the subject closest to the task median
in stream-structure metrics.
"""

from pathlib import Path
import os
import sys

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams["pdf.use14corefonts"] = False
matplotlib.rcParams["pdf.fonttype"] = 42
matplotlib.rcParams["ps.fonttype"] = 42
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.diagnostics.generate_protocol_tta_diagnostics import (  # noqa: E402
    FIGURES,
    RESULTS,
    TASKS,
    merged_args,
)
from utils import get_target_dataset, set_seed  # noqa: E402


SELECTION_METRICS = [
    "single_class_batch_ratio",
    "mean_batch_label_entropy",
    "mean_classes_per_batch",
    "num_windows",
]

OUTPUT_NAMES = {
    "WESAD 3-class": "batch_composition_wesad_3class",
    "CASE arousal": "batch_composition_case_arousal",
    "CASE valence": "batch_composition_case_valence",
    "EmoWear arousal": "batch_composition_emowear_arousal",
    "EmoWear valence": "batch_composition_emowear_valence",
}


def select_representatives(structure):
    rows = []
    for task, group in structure.groupby("task", sort=False):
        values = group[SELECTION_METRICS]
        median = values.median()
        scale = (values.quantile(0.75) - values.quantile(0.25)).replace(0, 1)
        distance = (((values - median) / scale) ** 2).sum(axis=1)
        selected = group.loc[distance.idxmin()]
        rows.append(
            {
                "task": task,
                "subject": selected.subject,
                "selection_distance": float(distance.loc[selected.name]),
                **{column: selected[column] for column in SELECTION_METRICS},
            }
        )
    return pd.DataFrame(rows)


def load_batch_ratios(task, subject):
    spec = TASKS[task]
    args = merged_args(spec["cfg"], subject)
    set_seed(args.seed)
    loader = get_target_dataset(args)
    labels = np.concatenate([y.numpy().reshape(-1) for _, y in loader]).astype(int)
    counts = np.asarray(
        [
            np.bincount(labels[start : start + args.batch_size], minlength=args.num_classes)
            for start in range(0, len(labels), args.batch_size)
        ]
    )
    return counts / counts.sum(axis=1, keepdims=True), args.batch_size


def plot_heatmap(axis, ratios, title):
    image = axis.imshow(
        ratios.T, aspect="auto", vmin=0, vmax=1, cmap="viridis", interpolation="nearest"
    )
    axis.set_title(title, fontsize=10)
    axis.set_ylabel("Class")
    axis.set_yticks(np.arange(ratios.shape[1]))
    axis.set_xticks(np.arange(ratios.shape[0]))
    return image


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    structure = pd.read_csv(RESULTS / "stream_structure_by_subject.csv")
    representatives = select_representatives(structure)
    representatives.to_csv(
        RESULTS / "batch_composition_representative_subjects.csv", index=False
    )

    compositions = {}
    batch_rows = []
    for row in representatives.itertuples(index=False):
        ratios, batch_size = load_batch_ratios(row.task, row.subject)
        compositions[row.task] = (row.subject, ratios)
        for batch_index, proportions in enumerate(ratios):
            record = {
                "task": row.task,
                "subject": row.subject,
                "batch_index": batch_index,
                "configured_batch_size": batch_size,
            }
            record.update(
                {
                    f"class_{class_index}_ratio": float(value)
                    for class_index, value in enumerate(proportions)
                }
            )
            batch_rows.append(record)

        figure, axis = plt.subplots(figsize=(5.8, 2.5), layout="constrained")
        image = plot_heatmap(axis, ratios, f"{row.task}: {row.subject}")
        axis.set_xlabel("Online batch index")
        figure.colorbar(image, ax=axis, label="Window proportion")
        stem = OUTPUT_NAMES[row.task]
        figure.savefig(FIGURES / f"{stem}.png", dpi=300, facecolor="white")
        figure.savefig(FIGURES / f"{stem}.pdf", facecolor="white")
        plt.close(figure)

    pd.DataFrame(batch_rows).to_csv(
        RESULTS / "batch_composition_representative_by_batch.csv", index=False
    )

    figure, axes = plt.subplots(
        len(OUTPUT_NAMES), 1, figsize=(7.2, 10.2), layout="constrained"
    )
    for axis, task in zip(axes, OUTPUT_NAMES):
        subject, ratios = compositions[task]
        image = plot_heatmap(axis, ratios, f"{task} ({subject})")
    axes[-1].set_xlabel("Online batch index")
    figure.colorbar(image, ax=axes, label="Window proportion", shrink=0.72)
    stem = "batch_composition_representative_datasets"
    figure.savefig(FIGURES / f"{stem}.png", dpi=300, facecolor="white")
    figure.savefig(FIGURES / f"{stem}.pdf", facecolor="white")
    plt.close(figure)

    caption = (
        "Chronological within-batch ground-truth class proportions for one "
        "representative subject per task. Representative subjects are selected "
        "deterministically as the closest to the task median stream structure. "
        "Ground-truth labels are used only for post-hoc visualization and are "
        "never provided to test-time adaptation."
    )
    (RESULTS / "batch_composition_representative_caption.md").write_text(
        caption + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
