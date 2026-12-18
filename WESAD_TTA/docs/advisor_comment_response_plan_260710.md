# Advisor Comment Response Plan / 先生コメント対応整理

## Overview / 概要

この文書は、`docs/paper_tex/newest_paper.tex` に対する先生の指摘について、妥当性、実施済みの追加実験、論文本文へ反映すべき数式・表・文案、残る論文編集タスクを整理する。

This document summarizes the advisor's comments on `docs/paper_tex/newest_paper.tex`, the validity of each concern, completed follow-up experiments, paper-ready formulas/tables/text, and the remaining manuscript-editing tasks.

## Current Status After Follow-up Experiments / 追加実験後の現在状態

**日本語:**  
先生の主要指摘に対して、少なくとも実験で確認すべき2点は完了した。第一に、Online Percentile BN Mixingのdiversity gateについて、WESAD 3-classでdynamic gateとfixed-weight variantsを比較した。第二に、CASE/EmoWearの前処理future leakage懸念について、WESADと同じinitial-window正規化に揃えた全LOSO再学習・再評価を完了した。

**English:**  
Two experimentally verifiable concerns have been addressed. First, the diversity gate in Online Percentile BN Mixing was tested on WESAD 3-class against fixed-weight variants. Second, the preprocessing future-leakage concern in CASE/EmoWear was addressed by retraining and reevaluating all LOSO folds under the same initial-window normalization style used for WESAD.

**最終的な実験上の要点 / Main empirical takeaways:**

- **Gate ablation:** dynamic gate is not equivalent to a fixed mean source/EMA/current ratio, but a fixed `w_batch=0.13` condition with a different EMA schedule slightly outperformed it. Therefore, the paper should avoid claiming that the diversity gate alone is the decisive factor.
- **CASE after Option A:** CASE remains a clean contrast where current-batch normalization works well: `Norm/Tent/OFTTA/NOTE` reach roughly `0.56--0.58` Macro-F1 from Source `0.38--0.39`.
- **EmoWear after Option A:** EmoWear remains near-chance / weak-model boundary evidence: most methods stay around `0.45--0.48` Macro-F1.
- **OP-BN Smoothed after Option A:** OP-BN Smoothed is useful as a strict online BN-statistics diagnostic, but it is not a universal best-performing method on CASE/EmoWear.

### このMDを見て論文へ必ず反映すること / Mandatory Paper Edits from This Note

1. **CASE/EmoWear results:** replace previous full-recording-normalized CASE/EmoWear values with the initial-window-normalized values in Section 10, or explicitly label the old values as non-online preprocessing results and do not use them as the main online table.
2. **OP-BN Mixing method:** include the complete formulas in Section 4.1 so that the method is reproducible.
3. **Gate ablation:** include the three-condition ablation in Section 1.1, at least as a diagnostic table or paragraph.
4. **CASE vs EmoWear framing:** use the wording in Section 2.1: CASE is a useful contrast because methods recover from low Source; EmoWear is a boundary condition because methods remain near chance.
5. **Causal wording:** use Section 8.1. Do not claim a full cross-dataset causal chain.
6. **Preprocessing:** state that all datasets use initial-window normalization in the main online results.

---

## 1. Diversity Gate: What Is It and Does It Work?

### 指摘 / Comment

**日本語:**  
Online Percentile BN Mixing の `diversity gate` が何を意味し、本当に効いているのかが不明確。WESADでは単一クラスバッチが多いため、gateが常にcurrent batch統計を抑えているだけで、実質的には固定重みに近い可能性がある。

**English:**  
It is unclear what the diversity gate means and whether it actually contributes. Because WESAD has many single-class batches, the gate may simply suppress current-batch statistics almost all the time, behaving like a fixed low current-batch weight.

### 妥当性 / Validity

**日本語:**  
妥当。現在の原稿では `g_t = H(\bar{p}_t)/\log C` は定義されているが、gateの動的性そのものが性能に寄与しているか、source/EMAへのanchoringが効いているだけかを切り分けていなかった。

**English:**  
Valid. The current manuscript defines `g_t = H(\bar{p}_t)/\log C`, but it does not isolate whether dynamic gating itself improves performance or whether the gain mainly comes from anchoring BN statistics to source/EMA estimates.

### 対応 / Response

**日本語:**  
WESAD 3-classで `gateあり` と `gateなし固定重み` の追加ablationを実施した。

**English:**  
We ran an additional WESAD 3-class ablation comparing the dynamic gate against fixed-weight variants.

### 実験ログ / Result Logs

- `logs/wesad/compare_source_tent_oftta/260710_025214_WESAD3class_GateVsFixedRatioAblation_260710/`
- `logs/wesad/compare_source_tent_oftta/260710_025051_WESAD3class_GateVsFixedWeight_wb013_260710/`

### 結果 / Results

| Condition | Macro-F1 | Interpretation |
|---|---:|---|
| Dynamic Online Percentile BN Mixing | 0.6169 | Original dynamic gate |
| Fixed `w_batch=0.13`, gate-free EMA evidence | 0.6224 | Fixed current weight, but EMA becomes much larger |
| Mean-matched fixed source/EMA/current ratio | 0.5753 | Fixed ratio matched to dynamic mean weights |

### 論文での返答方針 / Paper Response

**日本語:**  
「平均固定比ではdynamic gateの性能を説明できない」ことは示せる。一方、固定 `w_batch=0.13` が僅かに高いため、`diversity gateのみが唯一の性能要因` とは主張しない。論文では、Online Percentile BN Mixingの効果は「source/EMA/current統計の選択・anchoring」と「gateによる動的制御」の組み合わせとして慎重に書く。

**English:**  
We can state that a fixed mean source/EMA/current ratio cannot explain the dynamic method's performance. However, since the fixed `w_batch=0.13` condition is slightly higher on average and changes the EMA schedule, we should not claim that the diversity gate alone is the sole causal factor. The paper should describe the method's effect as a combination of source/EMA/current anchoring and dynamic gate-based control.

### 1.1 論文に入れる文案 / Paper-ready Text

**English draft:**

```text
To test whether the diversity gate itself explains the WESAD gain, we compared
the dynamic OP-BN Mixing rule with two gate-free controls. A fixed mean
source/EMA/current ratio was substantially worse than the dynamic rule
(Macro-F1 0.5753 vs. 0.6169), indicating that the dynamic method is not simply
equivalent to using its average mixture weights. However, a fixed-current-weight
control with w_b=0.13 achieved 0.6224 Macro-F1 because removing the gate from
the EMA evidence schedule increased the target-EMA contribution. We therefore
do not claim that prediction-diversity gating alone is the sole source of the
gain. Rather, the results indicate that source/EMA anchoring, EMA accumulation,
and dynamic current-batch control jointly determine the behavior of BN-statistics
adaptation on WESAD.
```

**日本語メモ:**

```text
この結果は「gateが万能に効いた」とは書かない方がよい。
書くべきことは、固定平均比では説明できないが、w_batch固定+EMA強化でも近い/少し良い結果が出るため、
BN統計のanchoringとEMA更新スケジュールが本質的要素である、という整理。
```

---

## 2. CASE vs EmoWear: Why Is CASE a Useful Contrast but EmoWear a Boundary Case?

### 指摘 / Comment

**日本語:**  
CASEのSource Macro-F1はEmoWearより低いのに、CASEを有効な対比、EmoWearを分類器品質の境界事例として扱う基準が曖昧。

**English:**  
CASE Source performance is lower than EmoWear Source performance, yet the paper treats CASE as a useful contrast and EmoWear as a classifier-quality boundary case. The criterion is unclear.

### 妥当性 / Validity

**日本語:**  
妥当。ただし、分類器品質の判断基準はSource単体の値ではなく、「TTA/normalizationによってchance近傍から意味のある性能へ回復するか」で見るべき。

**English:**  
Valid. However, the criterion should not be Source performance alone. The key question is whether any TTA/normalization method can recover meaningful above-chance performance.

### 対応 / Response

**日本語:**  
Tableのchance baselineに加えて、案Aのinitial-window正規化再実験結果を用い、CASEとEmoWearの扱いを分ける基準を明示する。

**English:**  
Use chance baselines and the Option-A initial-window normalization results to explicitly state the criterion for separating CASE and EmoWear.

### 案A後の根拠 / Evidence After Option A

| Dataset/task | Source | Best current-batch/statistics method | Best Macro-F1 | Interpretation |
|---|---:|---|---:|---|
| CASE arousal | 0.3898 | OFTTA | 0.5786 | Clear recovery from low Source; usable contrast |
| CASE valence | 0.3831 | Norm | 0.5672 | Clear recovery from low Source; usable contrast |
| EmoWear arousal | 0.4501 | NOTE | 0.4840 | Small method spread; boundary condition |
| EmoWear valence | 0.4679 | OFTTA | 0.4777 | Small method spread; boundary condition |

### 論文での返答方針 / Paper Response

**日本語:**  
CASEはSourceが低くても、initial-window正規化後もNorm/Tent/OFTTA/NOTEによりMacro-F1が0.56--0.58程度まで改善するため、current-batch normalizationが機能する対照条件として扱える。一方、EmoWearはinitial-window正規化後も全手法が0.45--0.48程度に集中し、二値タスクのchance付近に留まるため、TTAの有効性というより、分類器品質が十分でない場合の境界条件として扱う。

**English:**  
CASE can be treated as a meaningful contrast because, even after initial-window normalization, Norm/Tent/OFTTA/NOTE recover Macro-F1 to roughly 0.56--0.58 despite low Source performance. This shows that current-batch normalization can exploit the signal. EmoWear remains in a narrow 0.45--0.48 range across methods, close to binary-task chance, so it should be treated as a classifier-quality boundary condition rather than strong evidence about protocol effects.

### 2.1 論文に入れる文案 / Paper-ready Text

**English draft:**

```text
CASE and EmoWear should not be interpreted in the same way. In CASE, Source
performance is low, but current-batch normalization methods recover performance
to approximately 0.56--0.58 Macro-F1 after the initial-window normalization
rerun. Thus, CASE serves as a useful contrast to WESAD: when the chronological
stream is less block-structured, current-batch statistics can be representative
and beneficial. In EmoWear, by contrast, all methods remain within a narrow
0.45--0.48 Macro-F1 range. We therefore treat EmoWear as a boundary condition
where base classifier or signal quality limits what can be concluded about TTA,
rather than as strong evidence for or against a specific TTA mechanism.
```

**日本語メモ:**

```text
CASEはSource値だけを見ると低いが、Norm/Tent/OFTTA/NOTEで大きく回復するため、
「モデルが動く対照条件」として扱える。EmoWearは何をしても低く狭い範囲なので、
プロトコル差の証拠ではなく、TTA以前の分類器/信号品質の境界条件として扱う。
```

---

## 3. Difference from TEMA / DELTA / NOTE

### 指摘 / Comment

**日本語:**  
Online Percentile BN MixingがTEMA、DELTA、NOTEと本質的に何が違うのかが関連研究で明確に書かれていない。

**English:**  
The manuscript does not clearly state how Online Percentile BN Mixing differs from TEMA, DELTA, and NOTE.

### 妥当性 / Validity

**日本語:**  
妥当。現状では「関連する」とだけ書かれており、査読者には既存手法の焼き直しに見える可能性がある。

**English:**  
Valid. The current wording only says these methods are related, which may make the method look like a reimplementation of prior work.

### 対応 / Response

**日本語:**  
関連研究または手法説明に、1--2文で差分を明記する。

**English:**  
Add one or two explicit sentences in Related Work or Method to clarify the differences.

### 論文での返答方針 / Paper Response

**日本語:**  
TEMAはtarget EMA統計を中心に扱う。DELTAはbatch renormalizationとloss weightingを用いる。NOTEはmemory samplingで適応バッチを安定化する。一方、本研究のOnline Percentile BN Mixingは、target sampleを保存せず、source / target EMA / current batchの3つのBN統計量を、対象被験者内の過去予測多様性に対するonline percentileに基づいて混合する。

**English:**  
TEMA primarily uses target EMA statistics. DELTA uses batch-renormalization-style correction and dynamic loss weighting. NOTE stabilizes adaptation through memory sampling. In contrast, Online Percentile BN Mixing stores no target samples for BN-statistics adaptation and mixes source, target-EMA, and current-batch BN statistics using the current batch's subject-local online percentile of prediction diversity.

### 3.1 論文に入れる文案 / Paper-ready Text

**English draft:**

```text
OP-BN Mixing is related to prior BN-based TTA methods but differs in what is
controlled. TEMA emphasizes target EMA statistics, DELTA combines
batch-renormalization-style correction with loss weighting, and NOTE stabilizes
adaptation by sampling from target memory. OP-BN Mixing does not store target
samples for BN-statistics adaptation and does not update affine parameters;
instead, it mixes source, target-EMA, and current-batch BN statistics according
to the current batch's online percentile of prediction diversity within the
same target user stream.
```

**日本語メモ:**

```text
NOTEとの差別化で「memoryを使わない」「BN統計混合だけ」を明示する。
DELTAとの差別化で「batch renormalization/loss weightingではなく3統計の混合」と書く。
TEMAとの差別化で「target EMAだけでなくsource/currentも混ぜる」と書く。
```

---

## 4. Reproducibility of Online Percentile BN Mixing

### 指摘 / Comment

**日本語:**  
`w_s, w_e, w_b` の最終計算式、`K=128` の意味、abrupt prediction-distribution change、high uncertainty、二値タスクでの確率分布変換が本文で十分に定義されていない。

**English:**  
The manuscript does not sufficiently define the final computation of `w_s, w_e, w_b`, the meaning of `K=128`, abrupt prediction-distribution change, high uncertainty, and the probability conversion for binary sigmoid tasks.

### 妥当性 / Validity

**日本語:**  
妥当。再現性に関わるため、本文に数式として明記すべき。

**English:**  
Valid. These are required for reproducibility and should be stated explicitly.

### 対応 / Response

**日本語:**  
本文のOnline Percentile BN Mixing節に以下を追加する。

**English:**  
Add the following definitions to the Online Percentile BN Mixing section.

### 追記すべき内容 / Content to Add

```text
g_t = H(p_bar_t) / log(C)
q_t = 0.5 if no history else (a_t + 1) / (n + 2)
w_raw = g_t q_t
r_t = (1 - temporal_stability_t)(1 - confidence_stability_t)
w_b,t = (1 - r_t) w_raw
N_t = N_{t-1} + |B_t| g_t
rho_t = 1 - exp(-N_t / K)
w_e,t = (1 - w_b,t) rho_t
w_s,t = (1 - w_b,t)(1 - rho_t)
```

**日本語:**  
`K=128` は、source統計からtarget EMA統計へどの速さで重みを移すかを決めるtarget evidence scaleとして定義する。二値タスクでは、sigmoid logit `z` を `(1 - sigmoid(z), sigmoid(z))` に変換してentropyとdiversityを計算する。

**English:**  
Define `K=128` as the target-evidence scale controlling how quickly the mixture shifts from source statistics to target EMA statistics. For binary tasks, convert the sigmoid logit `z` into `(1 - sigmoid(z), sigmoid(z))` before entropy and diversity calculations.

### 4.1 完全な数式 / Complete Formulas for the Paper

Use this notation in the method section.

- `B_t`: online test batch at time `t`
- `M = |B_t|`: number of windows in the batch, i.e., batch size
- `C`: number of classes
- `p_{i,t}`: predicted class probability vector for window `i` in batch `B_t`
- `\bar{p}_t = M^{-1}\sum_{i=1}^{M} p_{i,t}`: mean prediction distribution in the current batch
- `H(p) = -\sum_{c=1}^{C} p_c \log(p_c)`: entropy
- `g_t`: diversity gate
- `q_t`: smoothed online percentile rank of the current diversity gate
- `r_t`: self-calibrated risk from temporal change and uncertainty
- `w_{b,t}`, `w_{e,t}`, `w_{s,t}`: current-batch, target-EMA, and source BN-statistics weights
- `K=128`: target-evidence scale
- `N_t`: accumulated unlabeled target evidence

**Diversity gate:**

```text
g_t = H(\bar{p}_t) / \log C.
```

`g_t` is high when the current batch prediction distribution is spread across classes, and low when predictions are concentrated in a single class.

**Smoothed online percentile:**

Let `G_{t-1} = {g_1, ..., g_{t-1}}` be the gate history from previous target batches only. The current batch is not included when computing its own percentile.

```text
q_t = 0.5,                                      if |G_{t-1}| = 0,
q_t = (a_t + 1) / (|G_{t-1}| + 2),              otherwise,
a_t = #{g_j in G_{t-1} : g_j <= g_t}.
```

This is the smoothed percentile used in `Online Percentile BN Mixing Smoothed`. The unsmoothed variant uses `q_t = a_t / |G_{t-1}|` when the history is non-empty.

**Raw current-batch weight:**

```text
\tilde{w}_{b,t} = g_t q_t.
```

**Temporal stability and confidence stability:**

For `t=1`, set `s^{temp}_t = 1`, `s^{conf}_t = 1`, and `JS_t=0`. For later batches:

```text
JS_t = JS(\bar{p}_t, \bar{p}_{t-1})
     = 0.5 KL(\bar{p}_t || m_t) + 0.5 KL(\bar{p}_{t-1} || m_t),
m_t  = 0.5(\bar{p}_t + \bar{p}_{t-1}).
```

Let `J_{t-1}` be the previous JS-divergence history. If the history is too short or its median is nearly zero, set `s^{temp}_t=1`; otherwise:

```text
s^{temp}_t = min(1, median(J_{t-1}) / (JS_t + epsilon)).
```

Current sample entropy is:

```text
E_t = M^{-1} \sum_{i=1}^{M} H(p_{i,t}).
```

Let `E_{1:t-1}` be the previous entropy history. If the history is too short or its median is nearly zero, set `s^{conf}_t=1`; otherwise:

```text
s^{conf}_t = min(1, median(E_{1:t-1}) / (E_t + epsilon)).
```

**Risk and final current-batch weight:**

```text
r_t = (1 - s^{temp}_t)(1 - s^{conf}_t),
w_{b,t} = (1 - r_t) \tilde{w}_{b,t}.
```

`r_t` becomes large only when the prediction distribution changes abruptly and prediction uncertainty also increases.

**Target EMA evidence and source/EMA/current weights:**

```text
N_t = N_{t-1} + M g_t,
\rho_t = 1 - \exp(-N_t / K),
w_{e,t} = (1 - w_{b,t}) \rho_t,
w_{s,t} = (1 - w_{b,t})(1 - \rho_t).
```

These weights sum to one:

```text
w_{s,t} + w_{e,t} + w_{b,t} = 1.
```

**BN-statistics mixing:**

For each BN layer:

```text
\mu_t^{mix} = w_{s,t}\mu^{src} + w_{e,t}\mu_{t-1}^{ema} + w_{b,t}\mu_t^{batch},
(\sigma_t^2)^{mix}
            = w_{s,t}(\sigma^2)^{src}
            + w_{e,t}(\sigma^2)_{t-1}^{ema}
            + w_{b,t}(\sigma^2)_t^{batch}.
```

The current batch is evaluated using these mixed statistics. After prediction, the target EMA statistics are updated with the current batch statistics and used from the next batch onward:

```text
\mu_t^{ema} = \alpha \mu_{t-1}^{ema} + (1-\alpha)\mu_t^{batch},
(\sigma_t^2)^{ema}
            = \alpha(\sigma^2)_{t-1}^{ema}
            + (1-\alpha)(\sigma_t^2)^{batch}.
```

Default values:

```text
K = 128,  alpha = 0.8.
```

**Binary task probability conversion:**

If the model emits one sigmoid logit `z_i` for a binary task, convert it to a two-class probability vector before computing entropy, `g_t`, percentile, stability, and risk:

```text
p_{i,t} = (1 - sigmoid(z_i), sigmoid(z_i)).
```

If the model emits two logits, use the standard softmax probability vector.

### 4.2 論文に入れる文案 / Paper-ready Text

**English draft:**

```text
The hyperparameter K controls the source-to-target-EMA transition rate. It is
not a class count or a batch size; it is the target-evidence scale in
\rho_t = 1 - exp(-N_t/K). Larger K keeps the mixture closer to source statistics
for longer, whereas smaller K shifts the non-current weight toward target EMA
statistics more rapidly. In all strict online experiments we use K=128 and
EMA momentum 0.8.
```

```text
All quantities used by OP-BN Mixing are computed from the current and past
unlabeled target stream only. The current batch is first evaluated using the
mixed BN statistics, and the target EMA statistics are updated only after this
prediction, so no future target batch or target label is used.
```

**日本語メモ:**

```text
K=128は「M」やbatch sizeではない。sourceからEMAへどれだけ早く移行するかのスケール。
Mは現在バッチのwindow数、つまりbatch size。
```

---

## 5. Preprocessing Normalization Leakage in CASE / EmoWear

### 指摘 / Comment

**日本語:**  
WESADは最初の60 windowで正規化を初期化し以降固定しているが、CASE/EmoWearは対象被験者の全記録で正規化しており、future leakageになっている。プロトコル差と正規化差が交絡する。

**English:**  
WESAD initializes normalization from the first 60 windows and then fixes it, whereas CASE/EmoWear normalize using the full target recording. This introduces future leakage and confounds protocol differences with preprocessing differences.

### 妥当性 / Validity

**日本語:**  
非常に妥当。online TTAを主張する論文では重要な弱点になる。

**English:**  
Highly valid. This is a major weakness for a paper framed around online TTA.

### 実施済み対応 / Completed Response

**日本語:**  
既存結果を壊さないよう、CASE/EmoWearに `normalization_scope: initial_windows` を追加し、別processed/cache/checkpointで再実験できるようにした。

**English:**  
To avoid breaking existing results, `normalization_scope: initial_windows` was added for CASE/EmoWear, using separate processed/cache/checkpoint paths.

### 追加・変更ファイル / Added or Modified Files

- `data_processing/case.py`
- `data_processing/emowear.py`
- `cfg/dataset/case_arousal_initialnorm.yaml`
- `cfg/dataset/case_valence_initialnorm.yaml`
- `cfg/dataset/emowear_arousal_initialnorm.yaml`
- `cfg/dataset/emowear_valence_initialnorm.yaml`

### 完了した再実験 / Completed Re-run

**日本語:**  
先生の案Aとして、CASE/EmoWearもWESADと同じく「最初の64 windowsで正規化をfitし、その後固定する」条件で全LOSO再学習・再評価を完走した。これにより、CASE/EmoWearの評価でも対象被験者の未来windowを前処理正規化に使わない条件へ揃えた。

**English:**  
Following Option A, CASE and EmoWear were fully retrained and reevaluated under initial-window normalization: the scaler is fitted using only the first 64 windows and then fixed. This removes future-window usage from CASE/EmoWear preprocessing and aligns the procedure with the WESAD setting.

### 再実験ログ / Re-run Logs

- CASE arousal training:
  - `logs/case/train_fixed_loso/260710_113611/loso_fixed_epoch_results.csv`
- CASE valence training:
  - `logs/case/train_fixed_loso/260710_114443/loso_fixed_epoch_results.csv`
- EmoWear arousal training:
  - `logs/emowear/train_fixed_loso/260710_120508/loso_fixed_epoch_results.csv`
- EmoWear valence training:
  - `logs/emowear/train_fixed_loso/260710_131524/loso_fixed_epoch_results.csv`
- CASE arousal comparison:
  - `logs/case/compare_source_tent_oftta/260710_142531_CASEArousal_InitialNorm_PaperMethods_260710/source_tent_oftta_comparison.csv`
- CASE valence comparison:
  - `logs/case/compare_source_tent_oftta/260710_142552_CASEValence_InitialNorm_PaperMethods_260710/source_tent_oftta_comparison.csv`
- EmoWear arousal comparison:
  - `logs/emowear/compare_source_tent_oftta/260710_142612_EmoWearArousal_InitialNorm_PaperMethods_260710/source_tent_oftta_comparison.csv`
- EmoWear valence comparison:
  - `logs/emowear/compare_source_tent_oftta/260710_142645_EmoWearValence_InitialNorm_PaperMethods_260710/source_tent_oftta_comparison.csv`

### Initial-window 正規化での平均 Macro-F1 / Average Macro-F1 with Initial-window Normalization

| Dataset/task | Source | Norm | Tent | OFTTA | TEMA | DUA | NOTE | DELTA | Online Percentile BN Mixing Smoothed | Best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| CASE arousal | 0.3898 | 0.5727 | 0.5730 | 0.5786 | 0.4246 | 0.4231 | 0.5709 | 0.5246 | 0.4668 | OFTTA |
| CASE valence | 0.3831 | 0.5672 | 0.5671 | 0.5653 | 0.3966 | 0.3954 | 0.5641 | 0.5458 | 0.4530 | Norm |
| EmoWear arousal | 0.4501 | 0.4839 | 0.4839 | 0.4823 | 0.4499 | 0.4494 | 0.4840 | 0.4700 | 0.4759 | NOTE |
| EmoWear valence | 0.4679 | 0.4765 | 0.4765 | 0.4777 | 0.4665 | 0.4668 | 0.4768 | 0.4751 | 0.4723 | OFTTA |

### 論文での返答方針 / Paper Response

**日本語:**  
CASE/EmoWearのfuture leakage懸念には、initial-window正規化で再学習・再評価した結果を使って対応できる。CASEではSourceが低くてもNorm/Tent/OFTTA/NOTEが0.56--0.58程度まで改善し、current-batch normalizationが機能する対照として扱える。一方、EmoWearはinitial-window正規化後も全手法が概ね0.45--0.48付近で、TTA手法差よりも分類器品質の境界条件として扱うのが妥当。

**English:**  
The future-leakage concern can be addressed using the initial-window-normalized retraining and reevaluation results. CASE remains a meaningful contrast: despite low Source performance, Norm/Tent/OFTTA/NOTE reach approximately 0.56--0.58 Macro-F1. EmoWear remains near 0.45--0.48 across methods, so it is better framed as a classifier-quality boundary condition rather than strong evidence about protocol-dependent TTA behavior.

### 5.1 論文に入れる前処理記述 / Paper-ready Preprocessing Text

**English draft:**

```text
To keep the online evaluation protocol consistent across datasets, we avoid
normalizing a target user's stream using the full target recording. For each
target user, the preprocessing scaler is fitted only on the first 64 windows
and then fixed for all subsequent windows. This follows the same principle as
the WESAD preprocessing and prevents future target windows from affecting the
representation of earlier online batches. Labels are not used for this
normalization step.
```

**日本語メモ:**

```text
論文の前処理節では「CASE/EmoWearは全記録正規化」ではなく、案Aの結果を採用するなら
「全データセットで最初の64 windowsを使ってfitし以降固定」と書く。
WESADが以前60 windows表記なら、実装・表記を確認して64に揃えるか、WESADだけ60ならその理由を明記する。
現在の案AログではCASE/EmoWearは64 windows。
```

---

## 6. Shuffle Experiment Positioning

### 指摘 / Comment

**日本語:**  
WESAD shuffled streamは実運用ではないが、因果的切り分けの要なので、もっと前面に出すべき。

**English:**  
The shuffled WESAD stream is not a realistic deployment setting, but it is the key causal diagnostic and should be presented more prominently.

### 妥当性 / Validity

**日本語:**  
妥当。shuffleはmain evaluationではないが、WESAD内でsubject/model/batch sizeを固定して順序だけ変えるため、chronological orderingとbatch compositionの影響を切り分ける中心的な診断である。

**English:**  
Valid. Shuffling is not the main deployment evaluation, but it is the central within-WESAD diagnostic because it fixes subject pool, model, and batch size while changing order and induced batch composition.

### 論文での返答方針 / Paper Response

**日本語:**  
本文では、shuffledを「realistic online evaluationではない」と明記しつつ、WESAD内の主要なcausal diagnosticとしてResults前半に置く。表現は「batch compositionだけ」ではなく、「chronological ordering and induced batch composition」とするのが安全。

**English:**  
In the paper, keep the disclaimer that shuffled WESAD is not a realistic online evaluation, but present it early as the main within-WESAD causal diagnostic. Use the safer wording “chronological ordering and induced batch composition” rather than attributing everything to batch composition alone.

### 6.1 論文に入れる文案 / Paper-ready Text

**English draft:**

```text
We do not regard the shuffled WESAD stream as a realistic deployment setting.
Instead, we use it as an order-randomized diagnostic control. Because the target
subjects, trained checkpoints, window set, and batch size are kept fixed while
only the stream order is randomized, this comparison isolates the effect of
chronological ordering and the batch composition induced by that ordering within
WESAD.
```

**日本語メモ:**

```text
shuffleはmain evaluationではない。ただしWESAD内で順序だけを変えるため、
因果的切り分けに最も近い診断実験として本文前半に出してよい。
```

---

## 7. Batch-size Diagnostic

### 指摘 / Comment

**日本語:**  
バッチサイズを大きくすると単一クラス率は下がるが、性能は非単調であり、「バッチ構成が効く」という主張への反証に見える可能性がある。

**English:**  
Increasing batch size reduces the single-class ratio, but performance changes non-monotonically. This could look like a counterexample to the claim that batch composition matters.

### 妥当性 / Validity

**日本語:**  
妥当。batch sizeはバッチ構成だけでなく、BN統計量推定の安定性、EMA更新回数、1被験者あたりのオンライン更新回数も同時に変える交絡変数である。

**English:**  
Valid. Batch size changes not only class composition but also BN-statistics estimation stability, the number of EMA updates, and the number of online adaptation steps per subject.

### 論文での返答方針 / Paper Response

**日本語:**  
batch-size sweepは補助分析として扱い、構成だけを操作するshuffle実験とは明確に分ける。

**English:**  
Treat the batch-size sweep as a supporting diagnostic and clearly separate it from the shuffle experiment, which more directly manipulates chronological order and induced batch composition.

### 7.1 論文に入れる文案 / Paper-ready Text

**English draft:**

```text
The batch-size sweep should not be interpreted as a pure intervention on class
composition. Changing the batch size also changes the reliability of BN-statistics
estimation, the number of online updates per target user, and the frequency of
EMA-statistics updates. The non-monotonic trend therefore does not contradict
the shuffled-stream diagnostic; rather, it shows that batch size is a confounded
control variable in online BN-based TTA.
```

**日本語メモ:**

```text
batch sizeは構成だけでなくBN推定安定性・EMA更新回数・online更新回数も変える。
したがって「構成だけの反証」ではなく、交絡ありの補助診断として扱う。
```

---

## 8. Causal vs Associational Language

### 指摘 / Comment

**日本語:**  
論文内でcausalとassociationの表現が混在している。どの証拠が因果的で、どれが相関的かを分ける必要がある。

**English:**  
The manuscript mixes causal and associational language. It should distinguish which evidence is causal and which is associational.

### 妥当性 / Validity

**日本語:**  
妥当。WESAD内shuffleは因果的診断として扱えるが、WESAD/CASE/EmoWear間比較はタスク、センサ、前処理、ラベル定義、分類器品質が違うため相関的証拠に留めるべき。

**English:**  
Valid. The within-WESAD shuffle can be treated as a causal diagnostic, but cross-dataset comparisons among WESAD/CASE/EmoWear should remain associational because task, sensors, preprocessing, label definitions, and classifier quality differ.

### 論文での返答方針 / Paper Response

**日本語:**  
Introduction、Results、Discussion、Limitationsで用語を統一する。

**English:**  
Use consistent language in Introduction, Results, Discussion, and Limitations.

### 使うべき表現 / Recommended Wording

**日本語:**  
- WESAD内shuffle: causal diagnostic / causally isolated within WESAD
- データセット横断比較: associational evidence / protocol-dependent trend
- 全体主張: causal chainではなく protocol-aware characterization

**English:**  
- Within-WESAD shuffle: causal diagnostic / causally isolated within WESAD
- Cross-dataset comparison: associational evidence / protocol-dependent trend
- Overall claim: protocol-aware characterization, not a full causal chain

### 8.1 論文に入れる文案 / Paper-ready Text

**English draft for Introduction/Discussion:**

```text
Our goal is not to prove a universal causal chain across datasets. Instead, we
provide a protocol-aware characterization of online TTA for wearable affect
recognition. Within WESAD, the order-randomized diagnostic control causally
isolates the effect of chronological ordering and the batch composition induced
by that ordering. Across WESAD, CASE, and EmoWear, the evidence is associational,
because the datasets differ in sensors, labels, protocol, signal quality, and
base classifier behavior.
```

**English draft for Limitations:**

```text
The cross-dataset comparisons should be interpreted as associational rather than
causal evidence. Although the WESAD shuffle isolates ordering effects within a
fixed dataset, differences among WESAD, CASE, and EmoWear also reflect sensor
sets, annotation definitions, participant populations, and base model quality.
```

**日本語メモ:**

```text
causal chainという表現は避ける。
WESAD shuffleだけは「within-WESAD causal diagnostic」。
データセット横断は「associational / protocol-dependent trend」。
```

---

## 9. Recommended Next Steps / 次にやるべきこと

1. **完了 / Completed**  
   **日本語:** CASE/EmoWear initial-window正規化でsource modelを再学習した。  
   **English:** CASE/EmoWear source models were retrained with initial-window normalization.

2. **完了 / Completed**  
   **日本語:** CASE/EmoWearの主要手法比較を再実行した。  
   **English:** The main method comparison was rerun on CASE/EmoWear.

3. **未反映 / Not yet edited in paper**  
   **日本語:** `newest_paper.tex` にOnline Percentile BN Mixingの完全な数式を追加する。  
   **English:** Add complete Online Percentile BN Mixing equations to `newest_paper.tex`.

4. **未反映 / Not yet edited in paper**  
   **日本語:** gate ablation結果を本文または補助的な表に入れる。  
   **English:** Add the gate ablation result to the paper text or a supplementary table.

5. **未反映 / Not yet edited in paper**  
   **日本語:** CASEとEmoWearの扱い分け基準を明示する。  
   **English:** Explicitly define the criterion separating CASE from EmoWear.

6. **未反映 / Not yet edited in paper**  
   **日本語:** causal / associational の表現を全体で統一する。  
   **English:** Make causal/associational wording consistent throughout the paper.

7. **未反映 / Not yet edited in paper**  
   **日本語:** CASE/EmoWearのTable値を、full-recording正規化版ではなくinitial-window正規化版に置き換えるか、少なくとも本文で「Option A rerun」として明示する。  
   **English:** Replace the CASE/EmoWear table values with the initial-window-normalized results, or explicitly label them as the Option-A rerun in the manuscript.

---

## 10. Values Recommended for Paper Tables / 論文表に使う推奨値

**日本語:**  
CASE/EmoWearについてonline TTAの主張と整合する表を作るなら、以下のinitial-window正規化版を採用するのが最も安全である。旧結果は、対象被験者の全記録で正規化していたため、future leakage caveat付きの過去結果として扱う。

**English:**  
For CASE/EmoWear, the initial-window-normalized results below are the safest values for an online TTA manuscript. Older results should be treated as previous full-recording-normalized results with a future-leakage caveat.

| Dataset/task | Source | Norm | Tent | OFTTA | TEMA | DUA | NOTE | DELTA | Online Percentile BN Mixing Smoothed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| CASE arousal | 0.3898 | 0.5727 | 0.5730 | 0.5786 | 0.4246 | 0.4231 | 0.5709 | 0.5246 | 0.4668 |
| CASE valence | 0.3831 | 0.5672 | 0.5671 | 0.5653 | 0.3966 | 0.3954 | 0.5641 | 0.5458 | 0.4530 |
| EmoWear arousal | 0.4501 | 0.4839 | 0.4839 | 0.4823 | 0.4499 | 0.4494 | 0.4840 | 0.4700 | 0.4759 |
| EmoWear valence | 0.4679 | 0.4765 | 0.4765 | 0.4777 | 0.4665 | 0.4668 | 0.4768 | 0.4751 | 0.4723 |

### Table interpretation / 表の解釈

- **CASE:** Source is low, but BN/current-batch methods recover performance. This supports the contrast that balanced streams can make current-batch normalization useful.
- **EmoWear:** Performance remains close across methods and near the binary-task chance region. This should be framed as a boundary condition where the base classifier and/or signal quality limits TTA conclusions.
- **Online Percentile BN Mixing Smoothed:** The method is strict online and label-free, but it is not the best method on CASE/EmoWear. It should be presented as a diagnostic BN-statistics mixing variant rather than a universal performance winner.

## 11. Paper Table Snippets / 論文表スニペット

### 11.1 CASE / EmoWear Initial-window Normalization Results

Use these values if replacing the main cross-dataset table.

```latex
\begin{tabular}{lrrrrrrrrr}
\toprule
Dataset & Source & Norm & Tent & OFTTA & TEMA & DUA & NOTE & DELTA & OP-BN Mix. \\
\midrule
CASE Aro. & 0.390 & 0.573 & 0.573 & \textbf{0.579} & 0.425 & 0.423 & 0.571 & 0.525 & 0.467 \\
CASE Val. & 0.383 & \textbf{0.567} & 0.567 & 0.565 & 0.397 & 0.395 & 0.564 & 0.546 & 0.453 \\
EmoWear Aro. & 0.450 & 0.484 & 0.484 & 0.482 & 0.450 & 0.449 & \textbf{0.484} & 0.470 & 0.476 \\
EmoWear Val. & 0.468 & 0.477 & 0.477 & \textbf{0.478} & 0.467 & 0.467 & 0.477 & 0.475 & 0.472 \\
\bottomrule
\end{tabular}
```

Caption guidance:

```text
Macro-F1 under chronological LOSO online evaluation with initial-window
normalization. For each target user, the preprocessing scaler is fitted only on
the first 64 windows and then fixed, avoiding future-window leakage in CASE and
EmoWear.
```

### 11.2 Gate Ablation Table

```latex
\begin{tabular}{lrl}
\toprule
Condition & Macro-F1 & Interpretation \\
\midrule
Dynamic OP-BN Mixing & 0.6169 & Original dynamic gate \\
Fixed $w_b=0.13$ & 0.6224 & Fixed current weight; stronger EMA contribution \\
Mean-matched fixed ratio & 0.5753 & Fixed source/EMA/current ratio matched to dynamic mean \\
\bottomrule
\end{tabular}
```

Caption guidance:

```text
Diagnostic gate ablation on WESAD 3-class. The dynamic OP-BN rule is not
equivalent to a fixed mean source/EMA/current ratio, but the fixed-current
condition shows that the performance gain should not be attributed to the
diversity gate alone.
```

## 12. Claims Allowed vs. Claims to Avoid / 主張してよいこと・避けること

### Allowed / 書いてよい

- WESAD chronological ordering induces block-structured target streams and many single-class batches.
- WESAD shuffled control is a diagnostic, not a deployment setting.
- Within WESAD, shuffled order isolates the effect of chronological ordering and induced batch composition better than cross-dataset comparisons.
- CASE remains useful as a contrast after initial-window normalization because current-batch normalization methods recover performance.
- EmoWear should be framed as a boundary condition because all methods remain near chance / low Macro-F1.
- OP-BN Mixing Smoothed is a strict online, label-free BN-statistics diagnostic.
- Gate ablation suggests dynamic mixing is not equivalent to fixed mean weights, but source/EMA anchoring and EMA schedule are also important.

### Avoid / 書かない方がよい

- Do not claim OP-BN Mixing Smoothed is a universal SOTA method.
- Do not claim the diversity gate alone causes the WESAD improvement.
- Do not claim cross-dataset differences are causal proof.
- Do not use old CASE/EmoWear full-recording-normalized results as main online evidence without caveat.
- Do not treat shuffled WESAD as realistic online deployment.
- Do not merge CASE and EmoWear into one interpretation; CASE is a useful contrast, EmoWear is a boundary condition.

## 13. Checklist Before Editing `newest_paper.tex`

- [ ] Replace CASE/EmoWear result table values with Section 11.1 values.
- [ ] Add initial-window normalization description from Section 5.1.
- [ ] Add OP-BN Mixing formulas from Section 4.1.
- [ ] Add difference from TEMA/DELTA/NOTE from Section 3.1.
- [ ] Add gate ablation paragraph/table from Section 1.1 or 11.2.
- [ ] Add CASE vs EmoWear interpretation from Section 2.1.
- [ ] Add shuffled diagnostic wording from Section 6.1.
- [ ] Add batch-size caveat from Section 7.1.
- [ ] Replace broad causal-chain language with Section 8.1 wording.
