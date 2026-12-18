# OFTTA specification from evaluated WESAD_TTA code

Source files: `oftta_reference/adapt_algorithm/oftta.py`, `t3a.py`, and `common.py`.

## WeightedBN1d

The three `BatchNorm1d` layers are replaced in traversal order. Priors are geometric from 0.1 to 0.99: `[0.1, 0.31464265, 0.99]`.

For input `x` of shape `[B, C, T]`, batch statistics use axes `(0, 2)` and variance uses `unbiased=False`:

`mu_b = mean(x, axes=(0,2))`

`sigma_b = sqrt(var(x, axes=(0,2), unbiased=False) + eps)`

`mu = prior * source_running_mean + (1-prior) * mu_b`

`sigma = prior * source_running_std + (1-prior) * sigma_b`

`y = ((x - mu) / sigma) * gamma + beta`.

Source statistics are cloned at wrapper construction and never updated. Batch size 1 is valid because the temporal axis remains in the variance reduction. The evaluated mode is continual (`episodic=false`); no automatic reset occurs.

## T3A

Feature dimension is 64, taken from `model(..., return_feature=True)` immediately before the final linear classifier. Initial supports are final classifier weights; their pseudo-labels and entropy are computed from `W @ W.T + bias`. For every input batch, feature/logits are computed, then predicted class and softmax entropy are appended to the support memory. For each class, the lowest-entropy `K=16` supports are retained. Supports are L2-normalized, `prototype_weights = normalized_supports.T @ one_hot_labels`, then each prototype column is L2-normalized. Adapted logits are `feature @ normalized(prototype_weights)`. The current batch is added before its adapted logits are returned. Empty predicted classes contribute no new support; warm-up supports remain available.

## Evaluated online order

The evaluated script processes chronological windows in batches of 64, `shuffle=false`, `drop_last=false`, calls OFTTA once per batch, and is continual. Labels are only read after predictions for metrics.

This file records the actual Python implementation. Batch-1 and rolling-batch Android equivalence has not yet been validated and must not be assumed from the batch-64 result.
