# Android handoff

Use `best_model.pth` with `normalization.json`; they are a matched pair for the epoch-8 participant-split Source result. Input is float32 `[1,6,60]`, order `accX,accY,accZ,gyroX,gyroY,gyroZ`. Apply 60 Hz resampling and causal 60-sample windows every 6 samples. Model output is logits; apply softmax only for confidence. `too_wild` remains a rule-based Android label and `ignore` is a low-confidence post-process label.

ExecuTorch export used ExecuTorch 1.3.1, PyTorch 2.12.0+cu130 and XNNPACK. Golden input tolerance: normalized input 1e-5, logits 1e-4; observed portable max logit error is 1.91e-6 and predicted class agreement is 100% over the supplied 200-step stream.

For the evaluated OFTTA code, use the complete files in `oftta/complete_python_implementation`. It is continual (no reset), has per-class top-16 entropy supports, and uses the three BN priors in `OFTTA_SPEC.md`. The measured future-free option is rolling 64; it needs 6.3 s warm-up. Batch-1 did not match batch-64 performance. No Android Kotlin implementation is included.

Unresolved: the Android AAR must match ExecuTorch 1.3.1; validate the final AAR with the supplied golden stream. OFTTA internal-state golden traces are not yet generated.
