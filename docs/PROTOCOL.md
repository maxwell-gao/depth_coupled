# Research Protocol

## Research questions

**H1:** The statistics that relate to inverse-depth prediction errors predict the spectrum of function-space layer updates. **H2:** An allocator that uses this structure gives a lower validation NLL per total compute cost than a strong baseline.

The inverse-depth result does not prove that intermediate readouts are ensemble members. Do not claim a direct equivalence between readout covariance and Jacobian Gram matrices. A directional Gram probes only one update vector per parameter group. It is not a full Jacobian spectrum.

## Phase 0: software checks

Run all tests. Run one synthetic data train job. Check gradient signs, logits, saved checkpoints, and probe perturbation recovery. Synthetic tests do not count as scientific evidence.

## Phase 1: spectral prediction (H1)

Use natural text token files. Separate documents across train, calibration, validation, and test. Avoid overlapping windows across splits. Train 8-, 16-, and 24-layer models at a fixed width. Use at least three seeds and several checkpoints per model. Train at matched token budgets and report the comparison at matched training FLOPs separately.

Read intermediate logits with a shared normalization and unembedding. Mark these statistics as readout proxies. Measure the error covariance (use true-token negative log probabilities) and a direction-specific function-update Gram matrix in the CE Fisher metric. Keep the embedding group separate from Transformer blocks. Save the raw matrices.

H1 is supported only if a model fitted on calibration runs can predict held-out spectral properties of the update Gram. Compare against layer position, gradient-norm, random-permutation, constant-correlation, and shuffled-readout baselines. Use effective rank, leading eigenvalue share, and top-eigenspace overlap. Never treat correlation alone as a causal result.

The included probe uses a single finite-difference size. Add at least three sizes and check relative agreement before accepting H1. Make the probe batch sufficiently large and use multiple independent documents. Report uncertainty by document and run seed.

Stop H1 if predictions fail to beat the simple baselines on two held-out checkpoint groups or if finite-difference estimates are unstable. Record negative evidence.

## Phase 2: optimization response

From identical checkpoints and optimizer states, branch runs to constant LR, tuned layerwise LR, diagonal norm scaling, and coupled group scaling. Use the same token order, parameter budget, and validation data. Include an all-group common-scale control. Record update norms and training stability.

The prototype coupled method fits a damped quadratic to per-group output changes. Its probes use more compute than its train step. Measure this cost; do not assume that fewer optimizer steps imply a gain.

Compare NLL against (a) training tokens, (b) optimizer steps, (c) measured wall time, and (d) estimated GPU FLOPs. Provide an estimate method and label all FLOP values as estimates. A strong baseline must have a fair learning-rate search budget.

An H2 claim requires an actual end-to-end advantage with probe costs included; report a paired interval over seeds. A local Taylor fit alone is not evidence of training acceleration.

## Phase 3: scale transfer

Only after both gates pass: learn a compact parameterization of the cross-layer Gram, test transfer across checkpoints and layer counts, and compare optimizer variants on 4 GPUs. Do not expand search after a gate failure.

## Pre-registered failure conditions

- H1 fails if held-out prediction is no better than layer-position or norm baselines.
- H2 fails if the optimizer saves steps but consumes equal or more wall time or total estimated FLOPs.
- A result fails if its sign changes under a valid seed or split control and the uncertainty is not resolved.
- A result fails if the layerwise LR control matches it at the same compute cost.

## Numerical limits

Use fp32 for probes when possible. Save the perturbation scale and raw logits. Test the sign of each gradient direction. Check that all probes use the same weights. Do not include validation data in optimizer gradient steps, except in explicit diagnostic branches that are excluded from final model claims. For actual training probes, use training batches only; validation is for evaluation and scientific diagnosis.

## GPU budget

Reserve one A100 for short probes when possible. Use 4 A100 GPUs for the main DDP runs. Run one model family at a time. Start with an 8-layer pilot. Raise layer count only after correctness and throughput checks pass. Track GPU memory and utilization. Set a maximum wall-clock budget before each experiment and terminate runaway probes.
