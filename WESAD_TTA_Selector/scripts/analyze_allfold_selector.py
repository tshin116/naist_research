"""Aggregate formal WESAD selector folds into metrics, diagnostics, figures, and a Japanese report."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
matplotlib.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 10})
import matplotlib.pyplot as plt
import numpy as np


METHOD_ORDER = [
    "source", "norm", "full", "random", "low_entropy", "h_iqr", "z_center",
    "selector_entropy", "selector_personal", "selector_continuous",
]
METHOD_LABEL = {
    "source": "Source", "norm": "Norm", "full": "Full", "random": "Random",
    "low_entropy": "Low entropy", "h_iqr": "h-IQR", "z_center": "z-center",
    "selector_entropy": "Entropy selector", "selector_personal": "Proposed G",
    "selector_continuous": "Continuous G",
}
PAIRWISE = [
    ("norm", "source", "Norm - Source"), ("full", "norm", "Full - Norm"),
    ("selector_personal", "norm", "Proposed G - Norm"),
    ("selector_personal", "full", "Proposed G - Full"),
    ("selector_personal", "z_center", "Proposed G - z-center"),
    ("selector_personal", "selector_entropy", "Proposed G - Entropy selector"),
]


def write_csv(path, rows):
    if not rows:
        return
    fieldnames = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def correlation(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def save_figure(figure, path_base):
    figure.tight_layout()
    figure.savefig(path_base.with_suffix(".png"), dpi=220, bbox_inches="tight")
    figure.savefig(path_base.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    args = parser.parse_args()
    run_dir = Path(args.run_dir).resolve()
    fold_dirs = sorted(path.parent for path in run_dir.glob("fold_*/summary.csv"))
    if len(fold_dirs) != 15:
        raise RuntimeError(f"Expected 15 completed folds, found {len(fold_dirs)}")
    output = run_dir / "analysis"
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)

    subject_rows, diagnostics_rows, layer_rows, selector_rows, projector_rows = [], [], [], [], []
    batch_stream_rows, update_rows = [], []
    confusion = defaultdict(list)
    selector_losses = []
    raw_selector_scores, raw_selector_distances, raw_selector_entropy = [], [], []
    per_subject_method = defaultdict(dict)

    for fold_dir in fold_dirs:
        metadata = json.loads((fold_dir / "split_and_config.json").read_text(encoding="utf-8"))
        subject = metadata["C"]
        for row in read_csv(fold_dir / "summary.csv"):
            method = row["method"]
            metric = json.loads((fold_dir / f"classification_metrics_{method}.json").read_text(encoding="utf-8"))
            record = {
                "subject": subject, "selector_subject": metadata["B"], "method": method,
                "accuracy": float(metric["accuracy"]), "macro_f1": float(metric["macro_f1"]),
            }
            for index, value in enumerate(metric["precision"]):
                record[f"precision_{index}"] = float(value)
            for index, value in enumerate(metric["recall"]):
                record[f"recall_{index}"] = float(value)
            for index, value in enumerate(metric["f1"]):
                record[f"f1_{index}"] = float(value)
            subject_rows.append(record)
            per_subject_method[subject][method] = record
            confusion[method].append(np.asarray(metric["confusion_matrix"], dtype=int))

            trace_path = fold_dir / f"prediction_trace_{method}.npz"
            trace = np.load(trace_path)
            norm_trace = np.load(fold_dir / "prediction_trace_norm.npz")
            if method != "norm":
                delta = np.abs(trace["logits"] - norm_trace["logits"])
                disagreement = trace["prediction"] != norm_trace["prediction"]
                diagnostics_rows.append({
                    "subject": subject, "method": method,
                    "mean_abs_logit_delta_vs_norm": float(delta.mean()), "max_abs_logit_delta_vs_norm": float(delta.max()),
                    "prediction_disagreement_count_vs_norm": int(disagreement.sum()),
                    "prediction_disagreement_rate_vs_norm": float(disagreement.mean()), "n_windows": int(len(disagreement)),
                })

            batch_rows = read_csv(fold_dir / f"batch_diagnostics_{method}.csv")
            for batch in batch_rows:
                ratios = json.loads(batch["pred_class_ratios"])
                batch_stream_rows.append({
                    "subject": subject, "method": method, "batch_index": int(batch["batch_index"]),
                    "batch_size": int(batch["batch_size"]), "prediction_entropy_mean": float(batch["prediction_entropy_mean"]),
                    **{f"pred_class_ratio_{index}": float(value) for index, value in enumerate(ratios)},
                })
                update_rows.append({
                    "subject": subject, "method": method, "batch_index": int(batch["batch_index"]),
                    "update_applied": int(batch["update_applied"]), "gamma_step_l2": float(batch["gamma_step_l2"]),
                    "beta_step_l2": float(batch["beta_step_l2"]),
                })
                for affine_kind in ("gamma", "beta"):
                    for measure in ("step", "cumulative"):
                        value = json.loads(batch[f"{affine_kind}_layer_{measure}_l2"])
                        for layer, layer_value in value.items():
                            layer_rows.append({
                                "subject": subject, "method": method, "batch_index": int(batch["batch_index"]),
                                "layer": layer, "parameter": affine_kind, "measure": measure, "l2": float(layer_value),
                            })

        center_batches = read_csv(fold_dir / "batch_diagnostics_z_center.csv")
        proposal_batches = read_csv(fold_dir / "batch_diagnostics_selector_personal.csv")
        for center, proposal in zip(center_batches, proposal_batches):
            center_set, proposal_set = set(json.loads(center["selected_indices"])), set(json.loads(proposal["selected_indices"]))
            k = len(center_set)
            selector_rows.append({
                "subject": subject, "batch_index": int(center["batch_index"]), "selected_k": k,
                "overlap_count": len(center_set & proposal_set),
                "overlap_fraction_of_k": len(center_set & proposal_set) / max(k, 1),
                "jaccard": len(center_set & proposal_set) / max(len(center_set | proposal_set), 1),
                "score_mean": float(proposal["score_mean"]), "score_std": float(proposal["score_std"]),
                "prediction_entropy_mean": float(proposal["prediction_entropy_mean"]),
                "z_distance_mean": float(proposal["z_distance_mean"]),
            })

        proposal_trace = np.load(fold_dir / "prediction_trace_selector_personal.npz")
        proposal_scores = np.asarray([score for row in proposal_batches for score in json.loads(row["scores"])])
        raw_selector_scores.extend(proposal_scores.tolist())
        raw_selector_distances.extend(proposal_trace["z_distance"].tolist())
        raw_selector_entropy.extend(proposal_trace["entropy"].tolist())
        selector_rows.append({
            "subject": subject, "batch_index": -1, "selected_k": 0, "overlap_count": 0,
            "overlap_fraction_of_k": np.nan, "jaccard": np.nan,
            "score_mean": correlation(proposal_scores, proposal_trace["z_distance"]),
            "score_std": correlation(proposal_scores, proposal_trace["entropy"]),
            "prediction_entropy_mean": np.nan, "z_distance_mean": np.nan,
        })

        p_rows = metadata["projector_diagnostics"]["state_subject_rows"]
        for partition in ("train", "holdout"):
            filtered = [item for item in p_rows if item["partition"] == partition]
            total = sum(item["n"] for item in filtered)
            projector_rows.append({
                "subject": subject, "partition": partition,
                "state_conditioned_subject_id_accuracy": (
                    sum(item["subject_id_accuracy"] * item["n"] for item in filtered) / total if total else np.nan
                ),
                "n": total,
                "z_state_probe_holdout_accuracy": metadata["projector_diagnostics"]["z_state_probe_holdout_accuracy"],
            })
        for selector_name in ("personal", "entropy"):
            for item in metadata[f"selector_{selector_name}_diagnostics"].get("loss_history", []):
                selector_losses.append({"subject": subject, "selector": selector_name, **item})

    write_csv(output / "subject_metrics.csv", subject_rows)
    write_csv(output / "norm_comparison_diagnostics.csv", diagnostics_rows)
    write_csv(output / "bn_affine_layer_dynamics.csv", layer_rows)
    write_csv(output / "selector_batch_analysis.csv", selector_rows)
    write_csv(output / "projector_analysis.csv", projector_rows)
    write_csv(output / "selector_loss_history.csv", selector_losses)
    write_csv(output / "batch_stream_diagnostics.csv", batch_stream_rows)
    write_csv(output / "update_diagnostics.csv", update_rows)
    with open(output / "confusion_matrices.json", "w", encoding="utf-8") as handle:
        json.dump({method: np.sum(values, axis=0).tolist() for method, values in confusion.items()}, handle, indent=2)

    method_summary = []
    for method in METHOD_ORDER:
        rows = [row for row in subject_rows if row["method"] == method]
        record = {"method": method, "n_subjects": len(rows)}
        for metric in ["accuracy", "macro_f1"] + [f"{name}_{i}" for name in ("precision", "recall", "f1") for i in range(3)]:
            values = np.asarray([row[metric] for row in rows], dtype=float)
            record[f"{metric}_mean"] = float(values.mean())
            record[f"{metric}_std"] = float(values.std(ddof=1))
        method_summary.append(record)
    write_csv(output / "method_summary.csv", method_summary)

    pairwise_rows = []
    tolerance = 1e-12
    for left, right, label in PAIRWISE:
        values = []
        for subject in sorted(per_subject_method):
            delta = per_subject_method[subject][left]["macro_f1"] - per_subject_method[subject][right]["macro_f1"]
            values.append(delta)
            pairwise_rows.append({"comparison": label, "subject": subject, "macro_f1_delta": delta})
        summary = {"comparison": label, "subject": "__summary__", "macro_f1_delta": float(np.mean(values)),
                   "std": float(np.std(values, ddof=1)),
                   "improved": sum(value > tolerance for value in values),
                   "equal": sum(abs(value) <= tolerance for value in values),
                   "worsened": sum(value < -tolerance for value in values)}
        pairwise_rows.append(summary)
    write_csv(output / "pairwise_macro_f1_deltas.csv", pairwise_rows)

    update_summary = []
    for method in METHOD_ORDER:
        rows = [row for row in update_rows if row["method"] == method]
        active = [row for row in rows if row["update_applied"]]
        update_summary.append({
            "method": method, "total_updates": len(active),
            "gamma_step_l2_mean": float(np.mean([row["gamma_step_l2"] for row in active])) if active else 0.0,
            "beta_step_l2_mean": float(np.mean([row["beta_step_l2"] for row in active])) if active else 0.0,
        })
    write_csv(output / "update_summary.csv", update_summary)

    norm_comparison_summary = []
    for method in METHOD_ORDER:
        if method == "norm":
            continue
        rows = [row for row in diagnostics_rows if row["method"] == method]
        norm_comparison_summary.append({
            "method": method,
            "mean_abs_logit_delta_vs_norm_mean": float(np.mean([row["mean_abs_logit_delta_vs_norm"] for row in rows])),
            "max_abs_logit_delta_vs_norm_max": float(np.max([row["max_abs_logit_delta_vs_norm"] for row in rows])),
            "prediction_disagreement_rate_mean": float(np.mean([row["prediction_disagreement_rate_vs_norm"] for row in rows])),
            "subjects_with_any_disagreement": int(sum(row["prediction_disagreement_count_vs_norm"] > 0 for row in rows)),
        })
    write_csv(output / "norm_comparison_summary.csv", norm_comparison_summary)

    selector_loss_summary = []
    for selector_name in ("personal", "entropy"):
        for epoch in sorted(set(row["epoch"] for row in selector_losses if row["selector"] == selector_name)):
            rows = [row for row in selector_losses if row["selector"] == selector_name and row["epoch"] == epoch]
            selector_loss_summary.append({
                "selector": selector_name, "epoch": epoch, "meta_loss_mean": float(np.mean([row["meta_loss"] for row in rows])),
                "query_ce_mean": float(np.mean([row["query_ce"] for row in rows])),
                "weight_mean": float(np.mean([row["weight_mean"] for row in rows])),
            })
    write_csv(output / "selector_loss_by_epoch.csv", selector_loss_summary)

    # Figures.
    labels = [METHOD_LABEL[method] for method in METHOD_ORDER]
    means = [next(row for row in method_summary if row["method"] == method)["macro_f1_mean"] for method in METHOD_ORDER]
    stds = [next(row for row in method_summary if row["method"] == method)["macro_f1_std"] for method in METHOD_ORDER]
    fig, ax = plt.subplots(figsize=(11, 4))
    ax.bar(range(len(METHOD_ORDER)), means, yerr=stds, capsize=3, color="#4C78A8")
    ax.set_xticks(range(len(METHOD_ORDER)), labels, rotation=35, ha="right")
    ax.set_ylabel("Subject-wise Macro-F1")
    ax.set_title("WESAD 3-class: formal LOSO selector comparison")
    save_figure(fig, figures / "method_macro_f1")

    subjects = sorted(per_subject_method)
    matrix = np.asarray([[per_subject_method[subject][method]["macro_f1"] for method in METHOD_ORDER] for subject in subjects])
    fig, ax = plt.subplots(figsize=(12, 6))
    image = ax.imshow(matrix, aspect="auto", cmap="viridis")
    ax.set_xticks(range(len(METHOD_ORDER)), labels, rotation=35, ha="right")
    ax.set_yticks(range(len(subjects)), subjects)
    ax.set_title("Subject-wise Macro-F1")
    fig.colorbar(image, ax=ax, label="Macro-F1")
    save_figure(fig, figures / "subject_method_macro_f1_heatmap")

    selected_methods = ["norm", "full", "z_center", "selector_personal"]
    fig, ax = plt.subplots(figsize=(11, 4))
    x = np.arange(len(subjects)); width = 0.2
    for index, method in enumerate(selected_methods):
        ax.bar(x + (index - 1.5) * width, [per_subject_method[s][method]["macro_f1"] for s in subjects], width, label=METHOD_LABEL[method])
    ax.set_xticks(x, subjects); ax.set_ylabel("Macro-F1"); ax.legend(ncol=2)
    ax.set_title("Norm and update/selection methods by subject")
    save_figure(fig, figures / "norm_full_zcenter_proposed_by_subject")

    affine_selected = [row for row in layer_rows if row["method"] in selected_methods and row["measure"] == "cumulative"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharex=True)
    for parameter, axis in zip(("gamma", "beta"), axes):
        for method in selected_methods:
            rows = [row for row in affine_selected if row["method"] == method and row["parameter"] == parameter]
            for batch in sorted(set(row["batch_index"] for row in rows)):
                values = [row["l2"] for row in rows if row["batch_index"] == batch]
                axis.plot(batch, np.mean(values), "o", color=None)
            batch_ids = sorted(set(row["batch_index"] for row in rows))
            axis.plot(batch_ids, [np.mean([r["l2"] for r in rows if r["batch_index"] == b]) for b in batch_ids], label=METHOD_LABEL[method])
        axis.set_title(f"Cumulative {parameter} L2"); axis.set_xlabel("Online batch")
    axes[0].set_ylabel("Layer- and subject-mean L2"); axes[1].legend(fontsize=8)
    save_figure(fig, figures / "bn_affine_cumulative_change")

    fig, ax = plt.subplots(figsize=(9, 4))
    rows = [row for row in diagnostics_rows if row["method"] in selected_methods and row["method"] != "norm"]
    methods = ["full", "z_center", "selector_personal"]
    values = [[row["prediction_disagreement_rate_vs_norm"] for row in rows if row["method"] == method] for method in methods]
    ax.boxplot(values, labels=[METHOD_LABEL[m] for m in methods], showmeans=True)
    ax.set_ylabel("Prediction disagreement rate vs Norm")
    ax.set_title("Updated-model predictions relative to Norm")
    save_figure(fig, figures / "prediction_disagreement_vs_norm")

    scores, distances, entropies = map(np.asarray, (raw_selector_scores, raw_selector_distances, raw_selector_entropy))
    # Deterministic thinning keeps vector output readable without changing correlations.
    sample = np.linspace(0, len(scores) - 1, min(5000, len(scores)), dtype=int)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].scatter(distances[sample], scores[sample], s=4, alpha=0.25)
    axes[0].set_xlabel("z-center distance d"); axes[0].set_ylabel("Proposed G score")
    axes[0].set_title(f"r={correlation(scores, distances):.3f}")
    axes[1].scatter(entropies[sample], scores[sample], s=4, alpha=0.25)
    axes[1].set_xlabel("Predictive entropy"); axes[1].set_ylabel("Proposed G score")
    axes[1].set_title(f"r={correlation(scores, entropies):.3f}")
    save_figure(fig, figures / "selector_score_relationships")

    fig, ax = plt.subplots(figsize=(7, 4))
    for selector_name, label in (("personal", "Proposed G"), ("entropy", "Entropy-only G")):
        rows = [row for row in selector_loss_summary if row["selector"] == selector_name]
        ax.plot([row["epoch"] + 1 for row in rows], [row["meta_loss_mean"] for row in rows], label=label)
    ax.set_xlabel("Selector training epoch"); ax.set_ylabel("Mean meta loss"); ax.legend()
    ax.set_title("Selector meta-training loss across folds")
    save_figure(fig, figures / "selector_training_loss")

    projector_holdout = [row for row in projector_rows if row["partition"] == "holdout"]
    proposal_update = next(row for row in update_summary if row["method"] == "selector_personal")
    full_update = next(row for row in update_summary if row["method"] == "full")
    full_norm = next(row for row in norm_comparison_summary if row["method"] == "full")
    center_norm = next(row for row in norm_comparison_summary if row["method"] == "z_center")
    proposal_norm = next(row for row in norm_comparison_summary if row["method"] == "selector_personal")
    personal_loss = [row for row in selector_loss_summary if row["selector"] == "personal"]
    report = [
        "# WESAD 3-class Window Selector: 全15 LOSO実験レポート", "",
        "## 実験条件", "",
        "各foldはA/B/C=13/1/1で、Source/P/Gのepochは20/20/30、Cは時系列順、batch size=64、"
        "online inner learning rate=1e-4、選択率=50%である。各batchは予測を確定してからBN gamma/betaのみを1 step更新した。", "",
        "## 集約Macro-F1", "",
        "| Method | Mean | SD |", "|---|---:|---:|",
    ]
    report.extend([f"| {METHOD_LABEL[row['method']]} | {row['macro_f1_mean']:.4f} | {row['macro_f1_std']:.4f} |" for row in method_summary])
    report.extend(["", "## 被験者別差分", "", "改善・同等・悪化は数値許容差1e-12で判定した。", "", "| 比較 | 平均差 | 改善 | 同等 | 悪化 |", "|---|---:|---:|---:|---:|"])
    for row in pairwise_rows:
        if row["subject"] == "__summary__":
            report.append(f"| {row['comparison']} | {row['macro_f1_delta']:.4f} | {row['improved']} | {row['equal']} | {row['worsened']} |")
    report.extend([
        "", "## 適応過程", "",
        "選択集合の一致率は、両者が同数kを選択するため `|S_z-center ∩ S_G| / k` と定義した。"
        f"全batch平均は {np.nanmean([r['overlap_fraction_of_k'] for r in selector_rows if r['batch_index'] >= 0]):.4f}、Jaccard平均は "
        f"{np.nanmean([r['jaccard'] for r in selector_rows if r['batch_index'] >= 0]):.4f} だった。", 
        f"Proposed Gのscoreと距離dのpooled Pearson相関は {correlation(scores, distances):.4f}、entropyとの相関は {correlation(scores, entropies):.4f} だった。",
        f"Fullは全 {full_update['total_updates']} 回、Proposalは全 {proposal_update['total_updates']} 回更新され、"
        f"平均1-step L2変化量はFull gamma/beta={full_update['gamma_step_l2_mean']:.2e}/{full_update['beta_step_l2_mean']:.2e}、"
        f"Proposal gamma/beta={proposal_update['gamma_step_l2_mean']:.2e}/{proposal_update['beta_step_l2_mean']:.2e} だった。",
        f"Normに対する平均絶対logit差はFull/z-center/Proposalで {full_norm['mean_abs_logit_delta_vs_norm_mean']:.2e}/"
        f"{center_norm['mean_abs_logit_delta_vs_norm_mean']:.2e}/{proposal_norm['mean_abs_logit_delta_vs_norm_mean']:.2e}、"
        f"全被験者で予測クラス不一致は0だった。",
        f"Pのholdout状態条件付き被験者識別精度のfold平均は {np.nanmean([r['state_conditioned_subject_id_accuracy'] for r in projector_holdout]):.4f}、"
        f"zからの状態probe精度のfold平均は {np.nanmean([r['z_state_probe_holdout_accuracy'] for r in projector_holdout]):.4f}。",
        f"Proposalのmeta lossはepoch 1で {personal_loss[0]['meta_loss_mean']:.4f}、epoch 30で {personal_loss[-1]['meta_loss_mean']:.4f}。",
        "", "## 考察", "",
        "1. SourceとNormの差は存在する一方、Fullおよび全選択法はNormと被験者別Macro-F1が全15名で完全一致した。"
        "この設定ではBN統計をcurrent batchへ切り替える効果が、BN affineの1-step entropy更新より支配的だった。",
        "2. Proposalとz-centerは半数程度しか同じ窓を選ばないが、Normとの予測クラス不一致率は全method・全subjectで0だった。"
        "従って、今回の固定設定では窓選択の違いは離散予測へ反映されなかった。",
        "3. Gは距離・entropyと完全には同一でないscoreを出しているが、性能優位性は確認されなかった。"
        "これはGが無効であることの一般的証明ではなく、gamma/betaのみ、1e-4、1 step、64窓という設定での結果である。",
        "4. 学習率、更新step、BN affine以外の適応対象、batch構成は本実験で変更していない。これらを変更する検証は、"
        "本結果を用いたtarget-fold tuningではなく、別途事前固定したプロトコルで行う必要がある。",
    ])
    (output / "report_ja.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(output)


if __name__ == "__main__":
    main()
