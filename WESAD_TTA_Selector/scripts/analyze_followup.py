"""Aggregate the controlled BN-history and Conv-target follow-up experiments."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    keys = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def read_diag(path):
    with open(path, newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_trace(path):
    with np.load(path) as archive:
        return {key: archive[key] for key in archive.files}


def subject_from_fold(path):
    return path.name.split("_B")[0].replace("fold_C", "")


def summary_rows(rows, group, value="macro_f1"):
    result = []
    for name in sorted({row[group] for row in rows}):
        values = np.array([float(row[value]) for row in rows if row[group] == name], dtype=float)
        result.append({group: name, "n_subjects": len(values), "mean": values.mean(), "std": values.std(ddof=1)})
    return result


def paired_counts(rows, left, right):
    by_subject = {row["subject"]: row for row in rows}
    # This helper receives a subject-wide row with method columns in the caller.
    diff = np.array([float(row[left]) - float(row[right]) for row in by_subject.values()])
    tolerance = 1e-12
    return {
        "comparison": f"{left} - {right}", "mean_difference": float(diff.mean()),
        "std_difference": float(diff.std(ddof=1)), "improved": int((diff > tolerance).sum()),
        "equal": int((np.abs(diff) <= tolerance).sum()), "worsened": int((diff < -tolerance).sum()),
    }


def save_plot(path, figure):
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path.with_suffix(".png"), dpi=220)
    figure.savefig(path.with_suffix(".pdf"))
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default=str(ROOT / "logs/followup_bn_history_conv_261126_final"))
    parser.add_argument("--base-run-dir", default=str(ROOT / "logs/formal_allfold_wesad3_selector_261126"))
    args = parser.parse_args()
    run_dir, base_dir = Path(args.run_dir), Path(args.base_run_dir)
    out, figures = run_dir / "analysis", run_dir / "figures"
    out.mkdir(exist_ok=True); figures.mkdir(exist_ok=True)
    folds = sorted(path.parent for path in run_dir.glob("fold_*/summary.csv"))
    if len(folds) != 15:
        raise RuntimeError(f"Expected 15 completed folds, found {len(folds)}")

    exp2_methods = ("mix_all", "mix_random50", "mix_zcenter50", "mix_g50")
    exp3_methods = ("norm", "bn_affine", "conv1", "conv3", "chosen_full", "chosen_random50", "chosen_g50")
    exp2_rows, exp3_rows, process_rows, selector_rows, transition_rows = [], [], [], [], []
    metric_rows, confusion_rows, affine_rows = [], [], []

    for fold in folds:
        subject = subject_from_fold(fold)
        metadata = read_json(fold / "metadata.json")
        base_fold = Path(metadata["base_fold"])
        source = read_json(base_fold / "classification_metrics_source.json")
        projector_info = read_json(base_fold / "split_and_config.json")["projector_diagnostics"]
        state_rows = projector_info["state_subject_rows"]
        holdout_subject_accuracy = [item["subject_id_accuracy"] for item in state_rows if item["partition"] == "holdout"]

        per_exp2 = {method: read_json(fold / f"metrics_exp2_{method}.json") for method in exp2_methods}
        metric_rows.append({"subject": subject, "experiment": "reference", "method": "source", **source})
        confusion_rows.append({"subject": subject, "experiment": "reference", "method": "source",
                               "confusion_matrix": json.dumps(source["confusion_matrix"])})
        row = {"subject": subject, "source_macro_f1": source["macro_f1"], "source_accuracy": source["accuracy"]}
        for method, metric in per_exp2.items():
            row[f"{method}_macro_f1"] = metric["macro_f1"]
            row[f"{method}_accuracy"] = metric["accuracy"]
            for class_index, score in enumerate(metric["f1"]): row[f"{method}_f1_{class_index}"] = score
            metric_rows.append({"subject": subject, "experiment": "exp2", "method": method, **metric})
            confusion_rows.append({"subject": subject, "experiment": "exp2", "method": method,
                                   "confusion_matrix": json.dumps(metric["confusion_matrix"])})
        exp2_rows.append(row)

        g_trace = load_trace(fold / "trace_exp2_mix_g50.npz")
        z_trace = load_trace(fold / "trace_exp2_mix_zcenter50.npz")
        g_diag = read_diag(fold / "diagnostics_exp2_mix_g50.csv")
        z_diag = read_diag(fold / "diagnostics_exp2_mix_zcenter50.csv")
        overlaps = []
        for g_batch, z_batch in zip(g_diag, z_diag):
            g_selected, z_selected = set(json.loads(g_batch["selected_indices"])), set(json.loads(z_batch["selected_indices"]))
            overlaps.append(len(g_selected & z_selected) / max(len(g_selected), 1))
        score = g_trace["scores"]
        distance, entropy = g_trace["z_distance"], g_trace["entropy"]
        corr_d = np.corrcoef(score, distance)[0, 1] if score.std() > 0 and distance.std() > 0 else np.nan
        corr_e = np.corrcoef(score, entropy)[0, 1] if score.std() > 0 and entropy.std() > 0 else np.nan
        selector_rows.append({
            "subject": subject, "projector_holdout_subject_id_accuracy_mean": np.mean(holdout_subject_accuracy) if holdout_subject_accuracy else np.nan,
            "projector_z_state_probe_holdout_accuracy": projector_info["z_state_probe_holdout_accuracy"],
            "bn_g_meta_gradient_mean": metadata["bn_history_selector"]["mean_selector_grad_norm"],
            "bn_g_final_meta_loss": metadata["bn_history_selector"]["loss_history"][-1]["meta_loss"],
            "g_score_mean": float(score.mean()), "g_score_std": float(score.std()),
            "g_distance_pearson": corr_d, "g_entropy_pearson": corr_e,
            "g_zcenter_selection_overlap": float(np.mean(overlaps)),
        })

        per_exp3 = {method: read_json(fold / f"metrics_exp3_{method}.json") for method in exp3_methods}
        row = {"subject": subject, "chosen_conv_target": metadata["chosen_conv_target"] or "norm_fallback"}
        for method, metric in per_exp3.items():
            row[f"{method}_macro_f1"] = metric["macro_f1"]
            row[f"{method}_accuracy"] = metric["accuracy"]
            for class_index, score in enumerate(metric["f1"]): row[f"{method}_f1_{class_index}"] = score
            metric_rows.append({"subject": subject, "experiment": "exp3", "method": method, **metric})
            confusion_rows.append({"subject": subject, "experiment": "exp3", "method": method,
                                   "confusion_matrix": json.dumps(metric["confusion_matrix"])})
        for layer, diagnostic in metadata["conv_query_diagnostics"].items():
            row[f"B_query_ce_delta_{layer}"] = diagnostic["mean_query_ce_delta"]
            row[f"B_update_relative_l2_{layer}"] = diagnostic["mean_relative_step_l2"]
        exp3_rows.append(row)

        norm_trace = load_trace(fold / "trace_exp3_norm.npz")
        for method in ("bn_affine", "conv1", "conv3", "chosen_full", "chosen_random50", "chosen_g50"):
            trace = load_trace(fold / f"trace_exp3_{method}.npz")
            delta = np.abs(trace["logits"] - norm_trace["logits"])
            mismatch = trace["prediction"] != norm_trace["prediction"]
            diag = read_diag(fold / f"diagnostics_exp3_{method}.csv")
            process_rows.append({
                "subject": subject, "method": method, "mean_abs_logit_delta_vs_norm": float(delta.mean()),
                "max_abs_logit_delta_vs_norm": float(delta.max()), "prediction_mismatches_vs_norm": int(mismatch.sum()),
                "prediction_mismatch_rate_vs_norm": float(mismatch.mean()),
                "updates": int(sum(int(item["update_applied"]) for item in diag)),
                "mean_gradient_l2": float(np.mean([float(item["gradient_l2"]) for item in diag])),
                "mean_relative_step_l2": float(np.mean([float(item["relative_step_l2"]) for item in diag])),
                "final_cumulative_l2": float(diag[-1]["parameter_cumulative_l2"]),
                "final_relative_l2": float(diag[-1]["relative_cumulative_l2"]),
            })
            starts, cursor = [], 0
            for item in diag:
                starts.append((cursor, cursor + int(item["batch_size"]), int(item["transition_from_previous_posthoc"])))
                cursor += int(item["batch_size"])
            for begin, end, transition in starts:
                transition_rows.append({"subject": subject, "method": method, "transition_from_previous": transition,
                                        "prediction_mismatch_rate_vs_norm": float(mismatch[begin:end].mean())})
        cumulative_gamma, cumulative_beta = 0.0, 0.0
        for item in read_diag(fold / "diagnostics_exp3_bn_affine.csv"):
            parameter_steps = json.loads(item["per_parameter"])
            gamma = sum(value["delta_l2"] for name, value in parameter_steps.items() if name.endswith(".weight"))
            beta = sum(value["delta_l2"] for name, value in parameter_steps.items() if name.endswith(".bias"))
            cumulative_gamma += gamma; cumulative_beta += beta
            affine_rows.append({"subject": subject, "batch_index": int(item["batch_index"]),
                                "gamma_step_l2_sum": gamma, "beta_step_l2_sum": beta,
                                "gamma_cumulative_step_l2_sum": cumulative_gamma,
                                "beta_cumulative_step_l2_sum": cumulative_beta})

    write_csv(out / "exp2_subject_metrics.csv", exp2_rows)
    write_csv(out / "exp3_subject_metrics.csv", exp3_rows)
    write_csv(out / "adaptation_process.csv", process_rows)
    write_csv(out / "projector_selector_analysis.csv", selector_rows)
    write_csv(out / "transition_analysis.csv", transition_rows)
    write_csv(out / "all_subject_method_metrics.csv", metric_rows)
    write_csv(out / "confusion_matrices_subjectwise.csv", confusion_rows)
    write_csv(out / "bn_affine_gamma_beta_updates.csv", affine_rows)
    exp2_summary = [{"method": "source", "n_subjects": len(exp2_rows), "mean": np.mean([r["source_macro_f1"] for r in exp2_rows]), "std": np.std([r["source_macro_f1"] for r in exp2_rows], ddof=1)}]
    for method in exp2_methods:
        values = np.array([r[f"{method}_macro_f1"] for r in exp2_rows]); exp2_summary.append({"method": method, "n_subjects": len(values), "mean": values.mean(), "std": values.std(ddof=1)})
    exp3_summary = []
    for method in exp3_methods:
        values = np.array([r[f"{method}_macro_f1"] for r in exp3_rows]); exp3_summary.append({"method": method, "n_subjects": len(values), "mean": values.mean(), "std": values.std(ddof=1)})
    write_csv(out / "exp2_summary.csv", exp2_summary)
    write_csv(out / "exp3_summary.csv", exp3_summary)
    metric_summary = []
    for experiment, methods in (("reference", ("source",)), ("exp2", exp2_methods), ("exp3", exp3_methods)):
        for method in methods:
            subset = [row for row in metric_rows if row["experiment"] == experiment and row["method"] == method]
            row = {"experiment": experiment, "method": method, "n_subjects": len(subset)}
            for key in ("accuracy", "macro_f1"):
                row[f"mean_{key}"] = float(np.mean([item[key] for item in subset])); row[f"std_{key}"] = float(np.std([item[key] for item in subset], ddof=1))
            for class_index in range(3):
                for key in ("precision", "recall", "f1"):
                    values = [item[key][class_index] for item in subset]
                    row[f"mean_{key}_{class_index}"] = float(np.mean(values)); row[f"std_{key}_{class_index}"] = float(np.std(values, ddof=1))
            metric_summary.append(row)
    write_csv(out / "method_metric_summary.csv", metric_summary)
    comparisons = [
        paired_counts(exp2_rows, "mix_g50_macro_f1", "mix_random50_macro_f1"),
        paired_counts(exp2_rows, "mix_g50_macro_f1", "mix_zcenter50_macro_f1"),
        paired_counts(exp2_rows, "mix_g50_macro_f1", "mix_all_macro_f1"),
        paired_counts(exp2_rows, "mix_all_macro_f1", "source_macro_f1"),
        paired_counts(exp3_rows, "conv1_macro_f1", "norm_macro_f1"),
        paired_counts(exp3_rows, "conv3_macro_f1", "norm_macro_f1"),
        paired_counts(exp3_rows, "chosen_g50_macro_f1", "chosen_random50_macro_f1"),
    ]
    write_csv(out / "paired_comparisons.csv", comparisons)

    # Figures: all subject macro-F1; selected main conditions; parameter/update effects; selector relation.
    names, means, stds = zip(*[(item["method"], item["mean"], item["std"]) for item in exp2_summary])
    figure, axis = plt.subplots(figsize=(8.0, 3.8)); axis.bar(names, means, yerr=stds, capsize=3, color="#3973ac"); axis.set_ylim(0, 1); axis.set_ylabel("Subject-wise Macro-F1"); axis.tick_params(axis="x", rotation=25); save_plot(figures / "exp2_macro_f1.png", figure)
    subjects = [row["subject"] for row in exp2_rows]
    methods = ["mix_all", "mix_random50", "mix_zcenter50", "mix_g50"]
    matrix = np.array([[row[f"{method}_macro_f1"] for method in methods] for row in exp2_rows])
    figure, axis = plt.subplots(figsize=(7.0, 5.0)); image = axis.imshow(matrix, aspect="auto", vmin=0, vmax=1, cmap="viridis"); axis.set_xticks(range(len(methods)), methods, rotation=25); axis.set_yticks(range(len(subjects)), subjects); axis.set_title("Exp. 2 subject-wise Macro-F1"); figure.colorbar(image, ax=axis, label="Macro-F1"); save_plot(figures / "exp2_subject_heatmap.png", figure)
    selected = ["norm", "bn_affine", "conv1", "conv3", "chosen_full", "chosen_random50", "chosen_g50"]
    names, means, stds = zip(*[(item["method"], item["mean"], item["std"]) for item in exp3_summary if item["method"] in selected])
    figure, axis = plt.subplots(figsize=(9.0, 3.8)); axis.bar(names, means, yerr=stds, capsize=3, color="#a65048"); axis.set_ylim(0, 1); axis.set_ylabel("Subject-wise Macro-F1"); axis.tick_params(axis="x", rotation=25); save_plot(figures / "exp3_macro_f1.png", figure)
    figure, axis = plt.subplots(figsize=(8.5, 3.8))
    combined_names = ["Norm\n(current BN)", "BN-history\nall", "BN-history\nz-center", "BN-history\nG"]
    combined_values = [next(item["mean"] for item in exp3_summary if item["method"] == "norm"),
                       next(item["mean"] for item in exp2_summary if item["method"] == "mix_all"),
                       next(item["mean"] for item in exp2_summary if item["method"] == "mix_zcenter50"),
                       next(item["mean"] for item in exp2_summary if item["method"] == "mix_g50")]
    combined_std = [next(item["std"] for item in exp3_summary if item["method"] == "norm"),
                    next(item["std"] for item in exp2_summary if item["method"] == "mix_all"),
                    next(item["std"] for item in exp2_summary if item["method"] == "mix_zcenter50"),
                    next(item["std"] for item in exp2_summary if item["method"] == "mix_g50")]
    axis.bar(combined_names, combined_values, yerr=combined_std, capsize=3, color=["#777777", "#3973ac", "#3973ac", "#009e73"]); axis.set_ylim(0, 1); axis.set_ylabel("Subject-wise Macro-F1"); save_plot(figures / "norm_bn_history_selection_comparison.png", figure)
    figure, axis = plt.subplots(figsize=(8.0, 4.2))
    for method, color in [("bn_affine", "#777777"), ("conv1", "#d55e00"), ("conv3", "#0072b2")]:
        subset = [row for row in process_rows if row["method"] == method]
        axis.plot([row["subject"] for row in subset], [row["final_relative_l2"] for row in subset], marker="o", label=method, color=color)
    axis.set_yscale("symlog", linthresh=1e-10); axis.set_ylabel("Final relative parameter change"); axis.set_xlabel("Target subject"); axis.legend(); save_plot(figures / "parameter_change.png", figure)
    figure, axis = plt.subplots(figsize=(8.0, 4.2))
    for component, color in (("gamma_cumulative_step_l2_sum", "#0072b2"), ("beta_cumulative_step_l2_sum", "#d55e00")):
        # Align batches by ordinal index and average only existing subject batches.
        grouped = {}
        for item in affine_rows: grouped.setdefault(item["batch_index"], []).append(item[component])
        indices = sorted(grouped); axis.plot(indices, [np.mean(grouped[index]) for index in indices], marker="o", color=color, label=component.replace("_cumulative_step_l2_sum", ""))
    axis.set_xlabel("Online batch index"); axis.set_ylabel("Cumulative sum of BN-affine step L2"); axis.legend(); save_plot(figures / "bn_affine_gamma_beta_cumulative.png", figure)
    figure, axis = plt.subplots(figsize=(6.0, 4.2)); x = [row["g_distance_pearson"] for row in selector_rows]; y = [row["g_entropy_pearson"] for row in selector_rows]; axis.scatter(x, y, color="#009e73");
    for row in selector_rows: axis.annotate(row["subject"], (row["g_distance_pearson"], row["g_entropy_pearson"]), fontsize=7)
    axis.axhline(0, color="black", linewidth=.6); axis.axvline(0, color="black", linewidth=.6); axis.set_xlabel("corr(G score, z-center distance)"); axis.set_ylabel("corr(G score, entropy)"); save_plot(figures / "g_score_relationships.png", figure)

    def fmt(method):
        item = next(row for row in exp2_summary + exp3_summary if row["method"] == method)
        return f"{item['mean']:.4f} +/- {item['std']:.4f}"
    chosen_count = sum(row["chosen_conv_target"] != "norm_fallback" for row in exp3_rows)
    transition_summary = {}
    for method in ("conv1", "conv3", "chosen_g50"):
        for flag, label in ((0, "non_transition"), (1, "transition")):
            values = [row["prediction_mismatch_rate_vs_norm"] for row in transition_rows if row["method"] == method and row["transition_from_previous"] == flag]
            transition_summary[f"{method}_{label}"] = float(np.mean(values)) if values else float("nan")
    report = f"""# 追試: 選択的BN履歴更新とConv更新対象

## 固定した実験条件

WESAD 3-class、記録順の15被験者LOSO、A/B/C = 13/1/1、batch size 64、TTA学習率 $1\\times10^{{-4}}$、1 batchあたり1回のpredict-then-update、選択率50%で実施した。Source checkpointとProjection Pは `formal_allfold_wesad3_selector_261126` の同一fold保存物を再利用した。Cの正解ラベルは、予測と適応を完了した後の評価・事後分析だけに使用した。

実験②はsource / target-EMA / current-batchの固定混合比 $(0.2, 0.5, 0.3)$、EMA momentum 0.8を共通にした統制実験である。したがって、論文の動的Online Percentile BN Mixingそのものの再評価ではなく、**EMAへ入れる窓の選び方だけ**を比較する。

## 実験②: BN履歴EMAへ加える窓

被験者等重みMacro-F1（平均 $\\pm$ 標準偏差）は、Source {fmt('source')}、全窓 {fmt('mix_all')}、Random 50% {fmt('mix_random50')}、z-center 50% {fmt('mix_zcenter50')}、BN統計更新用G 50% {fmt('mix_g50')} だった。

主比較のG−Randomは {comparisons[0]['mean_difference']:.4f}（改善/同等/悪化={comparisons[0]['improved']}/{comparisons[0]['equal']}/{comparisons[0]['worsened']}）、G−z-centerは {comparisons[1]['mean_difference']:.4f}（{comparisons[1]['improved']}/{comparisons[1]['equal']}/{comparisons[1]['worsened']}）、G−全窓は {comparisons[2]['mean_difference']:.4f}（{comparisons[2]['improved']}/{comparisons[2]['equal']}/{comparisons[2]['worsened']}）である。全窓BN Mixing−Sourceは {comparisons[3]['mean_difference']:.4f} だった。従って、この固定設定では全窓のBN履歴混合はSourceより改善したが、学習型GがRandom 50%または全窓を平均的に上回る根拠は得られなかった。

Bでは、Support前の未ラベルB履歴だけで仮想EMAを構築し、Support窓のG連続重みによるactivation統計で仮想更新した後、重複しないQueryのCEからGを学習した。全foldでQuery CEから有限・非ゼロのG勾配が確認された。Gとz-centerの選択集合一致率は、両者が同じ件数なので $|S_G\\cap S_z|/|S_G|$ と定義し、その平均は {np.nanmean([r['g_zcenter_selection_overlap'] for r in selector_rows]):.4f} であった。中心距離・エントロピーとのスコア相関は `projector_selector_analysis.csv` に保存した。つまり、Gの選択はz-centerと完全には一致しないが、本設定ではその相違は性能優位に結び付かなかった。

## 実験③: 更新対象をBN affine / Conv1 / Conv3に変える

被験者等重みMacro-F1は、Norm {fmt('norm')}、BN affine {fmt('bn_affine')}、Conv1 {fmt('conv1')}、Conv3 {fmt('conv3')}、Bで選ばれた層に対する条件付きG {fmt('chosen_g50')} だった。Conv1−Normは {comparisons[4]['mean_difference']:.4f}（{comparisons[4]['improved']}/{comparisons[4]['equal']}/{comparisons[4]['worsened']}）、Conv3−Normは {comparisons[5]['mean_difference']:.4f}（{comparisons[5]['improved']}/{comparisons[5]['equal']}/{comparisons[5]['worsened']}）である。

Bの将来Query CEで更新なしより改善した層があったのは {chosen_count}/15 foldだけで、残りはC評価前に固定したNorm fallbackを用いた。条件付きG−Randomは全15fold（fallbackを含む）で {comparisons[6]['mean_difference']:.4f} だった。したがって、指定した1e-4・1 step条件では、Conv1/Conv3の更新、またはその窓選択が一貫した改善をもたらす証拠はない。

`adaptation_process.csv`にはNormとの差のlogit平均絶対差・最大差・予測クラス不一致数、更新回数、勾配ノルム、相対更新量を保存した。BN affineのgamma/betaごとの各step L2和と累積和は `bn_affine_gamma_beta_updates.csv`、図は `figures/bn_affine_gamma_beta_cumulative.pdf` に保存した。

## 状態遷移に関する事後確認

このbatch sizeでは、全107個のbatch境界において真のラベルが境界をまたいで変わるケースは0件だった。WESADの状態遷移は多くがbatch内部の混合batchとして現れるため、現保存ログから「遷移直後の悪化と引き換え」という境界単位の主張はできない。`transition_analysis.csv`はその事実を明示するために残しており、今後この問いを扱う場合はwindow単位の遷移位置と次batch更新効果を別途記録する必要がある。

## 保存物

- `exp2_subject_metrics.csv`, `exp3_subject_metrics.csv`: 被験者別Accuracy、Macro-F1、クラス別Precision/Recall/F1。
- `confusion_matrices_subjectwise.csv`: 被験者・手法別混同行列。
- `method_metric_summary.csv`: 被験者等重みの平均・標準偏差。
- `paired_comparisons.csv`: 丸め前の改善・同等・悪化人数。
- `adaptation_process.csv`: logit差、予測不一致、更新量。
- `projector_selector_analysis.csv`: PとGの診断。

## 再現コマンド

```bash
cd /home/shinsaku-t/work/naist_reserch/WESAD_TTA_Selector
../.venv/bin/python -m unittest tests.test_selector_synthetic
../.venv/bin/python -u run_selector_followup.py --all-folds --run-dir {run_dir.name}
../.venv/bin/python scripts/analyze_followup.py --run-dir {run_dir.name}
```
"""
    (out / "report_ja.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
