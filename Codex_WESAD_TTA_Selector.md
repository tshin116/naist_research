# WESAD TTA Window Selector: Research Specification

## Goal

Test whether an online selector trained to estimate the value of entropy-based
BN-affine updates improves subject-level Macro-F1 more than selecting the same
number of windows by confidence or distributional centrality. The selector is
trained on a pseudo-new subject and evaluated on a disjoint target subject.

## Split and Leakage Rules

For outer target subject `C`, select one distinct selector-development subject
`B` by a predeclared configurable rule, and let `A` be all remaining subjects.
The source recognition model, reference feature extractor `E0`, and projector
`P` are trained using A only. `G` is meta-trained on B only. C labels are used
only after its pre-update predictions are stored for evaluation. No future C
batch, B/C raw windows, or B/C labels enter the C adaptation routine.

## Representation and Selector

`E0` is a frozen copy of the A-only source model and never shares BN buffers
with the adapted model. Its pre-classifier feature `h` is mapped to `z=P(h)`.
`P` is trained offline with one subject-ID head per emotion state; these heads
receive state labels only during A training. Its diagnostics report temporal
holdout subject-ID accuracy by state and a probe accuracy for predicting state
from `z`.

For support windows at time t, selector inputs are `z`, detached predictive
entropy `H`, and robust distance `d` to the prior target-history median. The
distance is the mean absolute deviation scaled dimensionwise by MAD. `G` is a
small MLP and yields `w=sigmoid(G(z,H,d))`. Its meta objective is

`L_support = sum(w_i H_i)/(sum(w_i)+eps)`,
`psi_next = psi - inner_lr grad_psi(L_support)`,
`L_selector = CE(Q; psi_next) + lambda (mean(w)-0.5)^2`,

where `psi` consists only of BN gamma and beta. Support and later query
windows are non-overlapping chronological windows. The functional inner update
uses no mutable source checkpoint or BN buffer.

## Target-Time Protocol

For each arriving C batch, predict every window before updating. Compute the
current batch BN statistics using all windows, score windows using only prior
history, select top-k (`k=max(1,floor(0.5*batch_size))`), then take one
entropy step on BN gamma/beta only. The update affects the next batch. Current
batch statistics are never recomputed on selected windows alone.

## Controlled Comparisons

All methods use the same A checkpoint, C stream, batch size, warm-up, BN rule,
inner learning rate, and one update step: source; current-batch BN without
affine update; full-window entropy update; random top-k; lowest entropy;
feature-h IQR centrality; z-history centrality; entropy-only learned selector;
proposed selector; and continuous-weight selector evaluation. Logs retain
batch index, selected indices, scores, prediction class ratios, and post-hoc
label analyses.

## Initial Scope

WESAD 3-class (baseline/stress/amusement), chronological 5-s non-overlapping
windows, eight chest channels, batch size 64, and the existing label mapping
are used first. A synthetic test verifies nonzero finite meta-gradients,
gamma/beta-only updates, equal all-window BN computation, and future-label
causality. A real one-fold command then trains A -> P -> G and evaluates C;
the same entry point supports all folds.
