# Inverse depth scaling and optimizer dependent functional geometry

The fixed spectral procedure passed its primary gate for Muon and failed for AdamW.
The model and direction identity predictor also passed its separate gate.
These prediction results did not produce a useful diagonal update rule under the independent local test.
The local utility gate failed. Optimizer development stopped before full intervention training.

All four fixed depth forms failed the added-depth error criterion for both optimizers.
This result limits the tested finite-budget extrapolation. It does not identify an asymptotic exponent.

The earlier AdamW failure and negative mechanism study remain unchanged.
The new positive Muon prediction result does not supply a physical cause for those earlier failures.

| Question | Result | Scope |
| --- | --- | --- |
| H1 spectral correspondence | Muon PASS; AdamW FAIL | Fixed held-seed procedure, held depths and checkpoints |
| H2 identity prediction | PASS | Combined model and direction identity model versus the base |
| H3 added-depth prediction | All eight form tests FAIL | Four forms, two optimizers, depth 32, three seeds |
| H4 local utility | FAIL | Fixed diagonal allocation, 64 updates, two source checkpoints |
| Full intervention training | Not permitted | The failed utility gate stops this stage |

The Muon gate uses controls and vector readout features together.
It is not a test of an inverse-depth statistic alone.
Separate pass and fail decisions do not prove a significant difference between optimizer families.

[Prior results and numerical amendment](prior_evidence.md)

## Methods and prior evidence

### Scope and prior evidence

This study tests a relation between internal prediction errors and directional update geometry. It does not measure the full Jacobian spectrum. The earlier AdamW H1 failure and the later negative mechanism tests remain valid. New models, predictors and independent confirmation data do not change those results.

A positive spectral gate is a prediction result under the tested conditions. It does not establish a useful optimizer, an asymptotic depth law or a change in the computational role of depth.

### Matched training and optimizer development

The original main grid has 18 fresh runs. It crosses depths 8, 16 and 24 with seeds 11, 22 and 33 and two optimizers. Matched optimizer pairs start with identical parameter values and use identical token streams. Width is 256, head count is 4, context length is 128 and vocabulary size is 8192. The tokenizer and WikiText-103 data splits are fixed.

Each main run has 32768 steps. Four GPUs each use batch size 16. The global batch contains 8192 tokens per step, for 268435456 tokens per run. The learning rate has a fixed 200-step warmup and is constant after warmup. Training uses bf16 forward computation and fp32 parameter and optimizer storage. The code saves full states at eight fixed steps.

Both optimizers use a separate bounded development search. Each family has 12 first-round candidates and two second-round candidates. The rounds use depth 8 with seed 101 and depth 16 with seed 202. Each development run has 8192 steps. Selection uses development validation losses only. All candidates, including poor results, remain in the record. The selected settings are fixed for the main grid and the added depth.

Muon updates hidden matrices. Q, K and V use separate matrix updates. Five bf16 Newton-Schulz steps use coefficients 3.4445, -4.7750 and 2.0315 in the reference operation order. Matrix updates use the documented square-root shape factor. Embeddings, the tied output matrix, biases and normalization parameters use auxiliary AdamW. The complete optimizer states and actual parameter-group updates are saved. This finite polynomial is not an exact polar decomposition.

These comparisons concern two separately tuned optimizer configurations.
The Muon condition includes auxiliary AdamW groups and its own selected hyperparameters.
The study does not isolate matrix orthogonalization from auxiliary optimization or momentum settings.

### Directional function-update geometry

Group 0 contains the tied embedding and output weights, position embeddings and final normalization. Each Transformer block is a separate group. Full measurements retain group 0. Block prediction scores exclude group 0 and report its trace share separately.

A native candidate direction is the actual displacement from the saved optimizer state under a fixed probe training batch. The two probe batches use seeds 4991 and 5991 and contain two contexts each. These are standardized diagnostic batches. They are not the next global training batch from the original trajectory. The measurement restores the input weights and optimizer state.

Each destination model is probed with native directions from both trained models, negative gradients from both models and two controlled random directions. The parameter coordinates are fixed by the common architecture. A direction transplanted from another trained model is not a native update at the destination. The factorial comparison therefore measures controlled local effects in fixed parameter coordinates.

For a direction u_i in group i, the response is the directional final-logit derivative J_i u_i. The Gram is G_ij = mean_t[(J_i u_i)^T H_t (J_j u_j)]. Here H_t = diag(p_t) - p_t p_t^T is the output cross-entropy Fisher metric. The common metric uses the mean probabilities of the matched models. The native metric uses the destination model probabilities.

Each diagnostic direction has group norm 0.1. The natural native target restores native update magnitudes by diagonal congruence and uses the native output metric. The normalized common target keeps equal group norms and uses the common metric. Block Grams are normalized to trace L. These two targets separate selected scale and metric effects. Neither target removes dependence on the chosen direction.

Central finite differences use h values 0.001, 0.002 and 0.004 in fp64. Full and block matrices must have finite values, symmetry, nonnegative eigenvalues within the stated numerical tolerance and positive trace. The maximum relative difference across scales must be below 0.05. A calibration pilot also checks against automatic directional derivatives. The full probe grid contains 54 jobs and 18 bounded batches.

### Internal readout statistics

At each block output, the current final normalization and tied output head give intermediate logits. The operation is fixed. Its parameter values can change during training. No separately trained intermediate head is used.

Scalar errors are true-token NLL values. Their sample covariance uses 256 token positions from two windows in one article. Vector errors are the intermediate probability vector minus the true-token indicator. The vector second moment averages vocabulary inner products over token positions. The centered vector covariance removes the mean probability-error vector. Scalar NLL covariance and probability-error covariance are different measurements.

For an error matrix M, A is the mean diagonal and C is the mean off-diagonal. The mean of all entries is C + (A-C)/L. This identity holds algebraically for any such matrix. It is not evidence for a depth law. It also does not determine the directional update Gram. The report retains A, C, their difference and ratio, diagonal variation, eigenvalue shares and effective rank.

Scalar and vector candidates each add 13 readout feature columns to a position-only or full-control feature set. The controls include gradient and update norms, weight-spectrum summaries and a sampled-label Fisher trace. A deterministic layer shuffle supplies a matched readout control. The full candidate list and every control remain fixed.

### Spectral fit, selection and confirmation

Fit checkpoints are 4096 and 8192. Selection checkpoints are 12288 and 24576. Final checkpoints are 16384 and 32768. Each role has 16 fixed articles. Each article supplies two fixed windows. Article roles are separate from the old studies.

A held-seed predictor uses only the other two seeds at depths 8 and 16 for fitting and selection. Depth 24 is excluded. The fit uses fixed ridge penalty 0.1, training-only standardization, equal record weights and 1/L^2 entry weights. Predicted matrices are projected to the positive semidefinite cone and trace normalized. The selected readout method has the lowest selection primary error, with a fixed name-based tie rule. There is no refit on selection observations.

The predictor selection file retains coefficients, method choices and input and source hashes. Final scoring requires the complete final measurement grid and matching source and input hashes. All selected methods, unselected candidates and controls are retained in the saved final score.

The primary error is the mean of three errors: absolute effective-rank error divided by depth, absolute leading-eigenvalue-share error, and one minus squared leading-eigenvector overlap. Matrix error, eigengap, full eigenvalue shares and top-two principal angles remain secondary outputs. A secondary metric cannot replace a failed primary gate.

For each optimizer, H1 requires a positive lower 95% paired bound against every declared control. It requires this result at both final checkpoints, pooled over depths and separately at depth 24. The natural native target defines the primary H1 claim. The normalized common target is a separate orientation-specific result.

H2 predicts normalized common-metric matrices from position, depth and training progress. Its fixed alternatives add trained-model identity, direction-source identity, or both identities with an interaction. Selection is separate from final scoring. The selected identity model must beat the base predictor at both final checkpoints and both depth scopes. All four factorial cells, all identity alternatives and all matrix contrasts are reported. A distance is not a fraction of explained variance.

Uncertainty uses 2000 paired hierarchical bootstrap replicates over seeds and articles. Paired optimizer settings and repeated observations remain together. There are only three independent training seeds and two fixed direction batches. Token windows and matrix entries are not independent samples. These limits restrict population claims.

### Depth scaling and cost

The scaling analysis keeps four forms: constant, inverse depth, inverse-square depth and logarithmic depth. Each nonconstant form has an intercept and one fixed transform. No form is chosen from confirmation performance. Three original depths cannot identify an asymptotic exponent.

The four budget axes are tokens, estimated training FLOPs, estimated training plus evaluation FLOPs, and measured GPU time. The analysis uses 32 logarithmically spaced budgets within the common observed range. It interpolates linearly in each cost axis and does not extrapolate. The large gap between evaluations at steps 1 and 1024 limits early curve interpretation. Sharp turns in that range can be interpolation effects.

Training FLOPs include the estimated optimizer arithmetic. They must not be counted twice. The arithmetic estimate is not measured hardware execution cost. Communication is timed but has no assigned arithmetic FLOP count. Measured time includes evaluation, state storage and wrapper runtime. Research probes and optimizer development are separate costs from the native-training frontiers.

The added-depth condition was fixed before its runs. It requires lower final-token NLL at each greater depth in every seed for both optimizers. The three nonconstant depth-32 predictions must also differ by at least 0.01 NLL. All four predictions were saved before depth-32 training. Separate short cost pilots check numerical and memory feasibility.

Six fresh depth-32 runs retain the selected optimizer settings and matched seed pairs. The primary depth check uses the saved final-token predictions and all three new-depth observations for each form. The predeclared absolute-error threshold is 0.01 NLL in every seed. Secondary comparisons keep the original budget points only where the new depth has support. The new depth reuses the training seeds; it is not a new-seed replication.

The total cap is 400 GPU hours and includes both prior studies. A saved amendment transfers 20 unused GPU hours from completed main training to scaling confirmation. It leaves the total and the conditional optimizer allocation unchanged. The original budget file and all earlier audits remain intact.

Measured time depends on these small models, the fixed batch size and the four-GPU setup.
It does not establish optimizer speed on other hardware or larger models.

### Independent local utility and stopping rule

A positive primary H1 or predictive H2 result permits only a separately frozen local utility test. It does not permit complete intervention training. The local test uses diagonal block scaling. It has no cross-layer coupling.

The confirmed held-seed Muon vector predictor supplies a block Gram. Coefficients are inverse square roots of its diagonal, normalized to unit root-mean-square and clipped to 0.5 through 2. At each update, a common factor preserves the native total block update norm. Group 0 and the native moment-state update are unchanged.

Controls are native tuned Muon, native tuned AdamW, a control-only predicted diagonal rule, and simple layer-position scaling. Only the position exponent is selected, from -0.5, 0 and 0.5 on calibration utility data. The readout predictor and its allocation rule are not refit.

Development uses depths 8 and 16, seed 11 and checkpoint 20480. Eight fixed calibration articles supply adaptation statistics and eight supply utility evaluation. Confirmation uses depth 24, seeds 11, 22 and 33 and checkpoints 20480 and 28672. It uses 16 calibration adaptation articles and 21 test articles selected by identity and length alone. These confirmation articles and checkpoint measurements were not used in spectral selection or final scoring.

Each branch continues for 64 updates on identical new training batches. The global batch remains 8192 tokens. Evaluation occurs before training and after 16 and 64 updates. The two checkpoint tests use fixed new stream seeds 7991 and 8991. Full branch states, exact training-batch hashes, article-window hashes and update-norm checks are retained.

The local cost includes feature measurement, prediction, loading, update scaling, synchronization, numerical checks, evaluation and state storage. Shared setup and wrapper time are charged in full to every hypothetical standalone method. They are not divided across compared methods. The actual job ledger records the actual total use. Unestimated arithmetic remains charged in measured time.

The complete local gate requires positive lower paired 95% bounds for candidate loss gain per GPU second against all three allocation controls at both checkpoints. Every seed must have positive candidate gain. At a common observed post-update time, candidate absolute NLL must also beat both native optimizers. A missing common time range fails the gate. There is no extrapolation.

A failed local gate stops optimizer development. There is no search over another allocation or refresh interval. A positive local gate still needs a separate complete-training design and all required baselines before a full compute-efficiency claim.

## Measured spectral results

The primary H1 gate passed for Muon and failed for AdamW.

The separate normalized common-metric gate gave the same pass and fail pattern.

The secondary result does not replace the failed primary AdamW gate.

AdamW failed two primary comparisons against the sharpness control at step 32768.

These comparisons used all depths together and depth 24 alone.

Their mean improvements were positive, but their lower paired bounds were below zero.

Thus, the failure does not show that all prediction information was absent.

Muon passed every declared comparison at both final checkpoints and both depth scopes.

The result applies to the fixed predictor selection procedure and the tested model family.

It does not show that scalar NLL statistics are sufficient.

The predictive H2 gate also passed.

Model identity, direction identity and their interaction can supply predictive information under the fixed comparison.

This result does not assign a causal share to each effect.

Matrix distances are not fractions of explained variance.

Only three independent training seeds were tested.

Repeated windows and matrix entries are not independent samples.

The bootstrap preserves seed and article groups, but cannot remove the small number of seeds.

The measured matrices describe chosen update directions and the output Fisher metric.

They are not full Jacobian spectra.

The results do not establish a change in the computational role of depth.

The earlier negative AdamW study and its failed mechanism tests remain separate evidence.

The present Muon result does not explain the earlier transfer failure.

A positive spectral gate permits the frozen independent local utility test.

It does not establish improved loss per unit of total compute.


### Complete gate outcomes

| Target | Optimizer | Passed | Comparisons | Failed comparisons |
| --- | --- | --- | ---: | ---: |
| natural_native | adamw | False | 36 | 2 |
| natural_native | muon | True | 36 | 0 |
| normalized_common | adamw | False | 36 | 1 |
| normalized_common | muon | True | 36 | 0 |

Each optimizer has its own gate against the declared controls.
A difference between gate decisions is not a direct significance test of the difference between optimizers.
The targets and fitted predictors also differ between optimizers.
The report therefore retains separate gate outcomes and the absolute errors.

The saved audit recomputed all clustered bootstrap gates.
The complete tables retain all controls, methods and descriptive metrics.

[Gate audit](../../results/optimizer_study/spectral_final_audit.json)

[All gate comparisons](../../results/optimizer_study/tables/h1_gate_comparisons.csv)

### Selected features and absolute errors

All held-seed AdamW selections used the full controls with scalar readout features.
All held-seed Muon selections used the full controls with vector readout features.
These choices were fixed before final scoring for both target definitions.

The Muon gate therefore supports this combined predictor under the tested conditions.
It does not show that inverse-depth statistics alone determine the update Gram.
AdamW selected scalar features, but its complete gate failed.
That failure does not prove that scalar features contain no useful information.

The following values are absolute prediction errors at the excluded depth 24.
They are means over the three seeds, fixed articles and direction batches.
A relative improvement over controls can coexist with substantial absolute error.

| Target | Optimizer | Step | Primary error | Rank error divided by depth | Leading share error | Leading vector error |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| natural_native | adamw | 16384 | 0.306056 | 0.340161 | 0.420110 | 0.157896 |
| natural_native | adamw | 32768 | 0.312122 | 0.343898 | 0.368820 | 0.223648 |
| natural_native | muon | 16384 | 0.280381 | 0.230141 | 0.341283 | 0.269719 |
| natural_native | muon | 32768 | 0.254612 | 0.188112 | 0.299785 | 0.275939 |
| normalized_common | adamw | 16384 | 0.306899 | 0.337221 | 0.427482 | 0.155994 |
| normalized_common | adamw | 32768 | 0.306638 | 0.332495 | 0.363295 | 0.224124 |
| normalized_common | muon | 16384 | 0.284618 | 0.229547 | 0.350466 | 0.273840 |
| normalized_common | muon | 32768 | 0.258522 | 0.191082 | 0.314449 | 0.270033 |

Leading vector error is one minus squared overlap. Zero means equal leading directions, up to sign.
The gate compares the mean of three error components. It does not require each component to beat every control.
Full seed ranges and all unselected methods remain in the complete tables.

[All descriptive spectral scores](../../results/optimizer_study/tables/h1_descriptive_seed_means.csv)

### Measured component errors

In the primary AdamW comparison at depth 24 and step 32768, the selected predictor had greater leading-vector error than the sharpness control.
Its lower errors for effective rank and leading eigenvalue share partly offset this difference.

| Component | Sharpness error minus selected error |
| --- | ---: |
| effective_rank | 0.099503367 |
| leading_share | 0.014730068 |
| leading_mode | -0.084278453 |

A positive difference favors the selected predictor. These component differences are descriptive and have no new confidence bounds.

![Primary component errors](../../results/optimizer_study/figures/components/natural_native.png)

Bars show the range of three seed means. They are not confidence intervals. Panels use separate vertical ranges.

### Measured target eigengaps

At depth 24 and step 32768, the primary AdamW target had mean relative eigengap 0.856851.
The minimum across 96 observations was 0.611228.
The relative eigengap is the difference between the two largest eigenvalues, divided by the largest eigenvalue.

INFERRED: The leading-vector error increase does not require nearly equal leading target eigenvalues in these observations.
This check does not show that the target eigenvector stays fixed during training.
It does not establish the cause of the prediction failure.

[Full eigengap description](../../results/optimizer_study/summaries/eigengaps.json)

### Embedding and output group

Group zero contains the tied embedding and output weights and final normalization.
The primary block spectrum excludes this group.
Its saved share is G00 divided by the full Gram trace before block normalization.

| Optimizer at depth 24 | Step | Mean group zero trace share | Minimum seed mean | Maximum seed mean |
| --- | ---: | ---: | ---: | ---: |
| adamw | 16384 | 0.119311 | 0.107597 | 0.126136 |
| adamw | 32768 | 0.097585 | 0.094625 | 0.102683 |
| muon | 16384 | 0.081639 | 0.070240 | 0.098050 |
| muon | 32768 | 0.084532 | 0.074790 | 0.095779 |

These values use natural update magnitudes and the native Fisher metric.
The complete table also retains all depths and the normalized common-metric condition.
Seed ranges are not confidence intervals.

A diagonal trace share is not a share of the combined update energy.
Cross-group terms can increase or reduce the combined response.
The block-spectrum gate therefore remains a claim about the specified Transformer groups.

[All saved group zero shares](../../results/optimizer_study/tables/group0/trace_shares.csv)

## Measured model and direction comparisons

All three held-seed selections chose the full identity model before final scoring.
This model includes trained-model identity, direction-source identity and their interaction.
The final gate compares this selection with the predictor that omits both identities.

| Step | Depth scope | Mean primary error improvement | Lower paired 95 percent bound | Upper paired 95 percent bound |
| ---: | --- | ---: | ---: | ---: |
| 16384 | All three depths | 0.014229314 | 0.014053859 | 0.014414398 |
| 16384 | 24 | 0.012371733 | 0.011997307 | 0.012705305 |
| 32768 | All three depths | 0.014294721 | 0.013907941 | 0.014682001 |
| 32768 | 24 | 0.012801713 | 0.012562179 | 0.013076289 |

The gate passed at both final checkpoints and both depth scopes.
It does not separately confirm that the full model beats each single-identity model.
The following means retain those alternatives without adding a new significance test.

| Step at depth 24 | Base | Model identity | Direction identity | Full identity |
| ---: | ---: | ---: | ---: | ---: |
| 16384 | 0.639352811 | 0.635079588 | 0.634841629 | 0.626981078 |
| 32768 | 0.629533663 | 0.625063971 | 0.624754878 | 0.616731950 |

### Measured factorial matrix differences

The four cells cross two destination models with two native direction sources.
The comparisons use equal group norms, a common output Fisher metric and trace-normalized block Grams.
A transplanted direction remains a controlled diagnostic. It is not the native update of the destination model.

Each distance divides the Frobenius norm of a contrast by the mean Frobenius norm of the four cell matrices.
The interaction contrast is G11 - G10 - G01 + G00.

| Contrast at depth 24 | Step 16384 | Step 32768 |
| --- | ---: | ---: |
| model at adamw direction | 0.457531 | 0.551042 |
| model at muon direction | 0.563568 | 0.700429 |
| direction at adamw model | 0.439920 | 0.486752 |
| direction at muon model | 0.277014 | 0.222056 |
| interaction | 0.611884 | 0.612636 |

These distances describe local matrix differences. They are not additive causal shares or fractions of explained variance.
INFERRED: Model and direction identities retain predictive information after the fixed depth and progress controls.
The measured interaction does not establish a change in the computational role of depth.

[Complete H2 comparison table](../../results/optimizer_study/tables/h2_gate_comparisons.csv)

[Complete factorial table](../../results/optimizer_study/tables/factorial_descriptive_seed_means.csv)

### Measured direction controls

All rows below use depth 24 at step 32768, equal parameter-direction group norms and the common Fisher metric.
Candidate directions come from their saved optimizer states.
Gradient directions are negative raw gradients from the stated source model.
The two random draws are fixed in matched parameter coordinates.

| Destination model | Direction source | Mean effective rank | Mean leading share | Mean off-diagonal ratio |
| --- | --- | ---: | ---: | ---: |
| AdamW | AdamW model gradient | 8.262004 | 0.392288 | 0.246918 |
| AdamW | Muon model gradient | 2.673509 | 0.823391 | 0.057237 |
| AdamW | AdamW candidate | 4.674834 | 0.658909 | 0.386331 |
| AdamW | Muon candidate | 12.414911 | 0.398873 | 0.106705 |
| AdamW | Random draw 1 | 8.995805 | 0.511585 | 0.086560 |
| AdamW | Random draw 2 | 8.375311 | 0.534882 | 0.082189 |
| Muon | AdamW model gradient | 1.273761 | 0.965571 | 0.023361 |
| Muon | Muon model gradient | 1.229736 | 0.970723 | 0.035560 |
| Muon | AdamW candidate | 1.961969 | 0.889473 | 0.037471 |
| Muon | Muon candidate | 2.007203 | 0.870198 | 0.164252 |
| Muon | Random draw 1 | 1.930587 | 0.892619 | 0.040721 |
| Muon | Random draw 2 | 1.880676 | 0.898177 | 0.037281 |

The off-diagonal ratio is the Frobenius norm after removal of the diagonal, divided by the full block Frobenius norm.
These are descriptive means. Complete seed ranges, both checkpoints, all depths, both metrics and both magnitude conditions remain in the saved table.
There are only two fixed random draws.

A low effective rank can arise from unequal diagonal responses.
It does not by itself show aligned layer computation or a change in the computational role of depth.
Equal parameter-direction norms do not equalize the norms of the functional responses.

The common Fisher metric is shared within one paired measurement.
It can change with the checkpoint and article.
Training-stage trends in this condition can therefore include changes in that shared metric.
Natural gradient magnitudes use unit learning rate. Natural random magnitudes use the saved raw draws.
Those conditions are diagnostics, not trained SGD or random optimizers.

[All 288 final conditions and seed ranges](../../results/optimizer_study/tables/directions/all_conditions.csv)

[Full spectra and native-reference distances](../../results/optimizer_study/direction_description.json)

## Reference definitions and limits

[Inverse-depth reference v2,31May2026](https://arxiv.org/html/2602.05970v2)

The paper compares ensemble-like error reduction with smooth-dynamics discretization. Its toy analysis uses a local quadratic loss expansion. Early training can show inverse-depth loss even when later behavior has another exponent. An inverse-depth trend alone therefore does not identify the computational mechanism. The paper does not give our readout-to-update Gram equality.

[Inverse-depth reference v1,08Oct2026](https://arxiv.org/html/2610.11063v1)

The controlled attention model separates shared error from error disagreement. The ensemble decomposition is exact for its defined effective layer predictors. Appendices relax several model assumptions, including shared value matrices and fixed context states. These extensions remain controlled models. They do not identify natural-text logit-lens covariance with optimizer-dependent directional update geometry.

[Heavy-tail layerwise rates](https://arxiv.org/html/2605.22297v3)

The method uses a Hill estimate from the upper half of weight-correlation eigenvalues. Larger estimated exponents receive larger rates. The paper also uses bounded rate mapping, smooth transitions and a limited active phase. Our weight-spectrum control records diagnostic features. It does not reproduce that optimizer or its schedule.

[Sharpness disparity](https://proceedings.mlr.press/v267/wang25dl.html)

The paper groups parameters by block type across the model. Its sampled-label gradient-square estimator gives a Fisher diagonal estimate, then an average by parameter count. Our diagnostic uses Transformer layer groups instead. It is a trace proxy, not a largest Hessian eigenvalue. A diagnostic comparison is not the original blockwise-rate method.

[SOAP](https://arxiv.org/html/2409.11321v2)

SOAP applies Adam in a basis from matrix-gradient second moments. The idealized Shampoo-Adafactor equivalence uses dataset averages, a scalar correction and inverse-square-root preconditioning. Practical running averages and infrequent basis updates differ. Matrix rotations and factor storage add costs. This relation does not identify internal prediction errors with the layer update Gram.

[BuPO](https://arxiv.org/html/2512.19673v3)

BuPO defines internal layer and module distributions through an output projection and studies their entropy during reinforcement learning. It is related work for internal readouts and supervision. Our readout includes final normalization and our objective remains next-token NLL. BuPO supplies no evidence for the spectral, mechanism or depth-scaling hypotheses in this study.

[Pinned Muon implementation](https://kellerjordan.github.io/posts/muon/)

The study fixes reference commit f98f1cacc0263b04290753e32be8d498c1efc806. It documents Newton-Schulz order, five iterations, shape normalization, auxiliary AdamW and the explicit split-QKV policy. These settings describe this implementation. They are not a claim that every later Muon variant uses the same normalization.


## Measured internal error structure

Muon has lower scalar and vector covariance C/A than AdamW in each final-checkpoint and depth mean.
Scalar diagonal variation is higher for Muon in each of those six comparisons.
These are descriptive paired summaries, with no new confirmation gate.
They do not establish that C/A causes either spectral prediction success or depth scaling.

| Optimizer | Depth | Step | Scalar C/A | Vector C/A | Scalar diagonal variation | Vector diagonal variation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| adamw | 8 | 16384 | 0.879943 | 0.936624 | 0.097020 | 0.073506 |
| adamw | 8 | 32768 | 0.854345 | 0.919668 | 0.164612 | 0.089608 |
| adamw | 16 | 16384 | 0.877531 | 0.940545 | 0.098556 | 0.073177 |
| adamw | 16 | 32768 | 0.861550 | 0.930965 | 0.124096 | 0.079909 |
| adamw | 24 | 16384 | 0.873110 | 0.942325 | 0.092322 | 0.074026 |
| adamw | 24 | 32768 | 0.859697 | 0.933923 | 0.116862 | 0.081823 |
| muon | 8 | 16384 | 0.831476 | 0.924933 | 0.330198 | 0.080290 |
| muon | 8 | 32768 | 0.798686 | 0.918157 | 0.269484 | 0.084411 |
| muon | 16 | 16384 | 0.843802 | 0.933964 | 0.281861 | 0.061882 |
| muon | 16 | 32768 | 0.641266 | 0.930028 | 0.478584 | 0.071107 |
| muon | 24 | 16384 | 0.866546 | 0.936858 | 0.232841 | 0.054206 |
| muon | 24 | 32768 | 0.776859 | 0.925623 | 0.367827 | 0.063826 |

Each mean uses three seeds and sixteen articles per seed.
The final checkpoints use matched articles. Fit and selection roles use other fixed articles.
The figure therefore keeps role labels and does not join different article pools with lines.
Bars show the range across seed means. They are not confidence intervals.

![Scalar and vector internal error structure](../../results/optimizer_study/figures/readouts/structure.png)

[All 1728 article readout records and paired summaries](../../results/optimizer_study/readout_description.json)

## Native training and finite budget scaling
At 268435456 training tokens, AdamW had lower validation NLL than Muon in all nine matched pairs.
This comparison uses the separately selected optimizer settings and the fixed validation protocol.
Muon passed the primary spectral prediction gate, but that result does not establish better training loss.

Each row below summarizes three independent training seeds. Time and GPU hours are means per run.

| Optimizer | Depth | Mean final NLL | Mean wall seconds | Mean GPU hours | Mean estimated training FLOPs | Maximum allocated GiB | Optimizer state MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| adamw | 8 | 3.454526 | 1090.69 | 1.2119 | 1.452851e+16 | 0.475 | 64.457 |
| adamw | 16 | 3.345527 | 2051.00 | 2.2789 | 2.564051e+16 | 0.737 | 112.661 |
| adamw | 24 | 3.297925 | 2999.97 | 3.3333 | 3.675250e+16 | 1.001 | 160.864 |
| muon | 8 | 3.527752 | 1336.77 | 1.4853 | 1.980370e+16 | 0.452 | 40.457 |
| muon | 16 | 3.416766 | 2376.05 | 2.6401 | 3.619087e+16 | 0.690 | 64.661 |
| muon | 24 | 3.355987 | 3414.40 | 3.7938 | 5.257804e+16 | 0.931 | 88.864 |

The 18 native training runs used 44.229595 GPU hours.
This total excludes development, probes, prior studies and the added depth.
The complete research ledger includes those costs.

The wall time includes evaluation, checkpoint storage and wrapper runtime.
Optimizer arithmetic and optimizer time are already included in training. Do not add them twice.
The allocated peak comes from PyTorch. Sampled device memory is a separate measurement.

A fixed-token comparison does not control training FLOPs or time.
The saved curves compare both optimizers at common observed budgets without extrapolation.
The gap between evaluations at steps 1 and 1024 limits interpretation of early interpolated curves.
These runs do not identify an asymptotic depth exponent or the limit after unbounded training.

[All 18 run records](../../results/optimizer_study/tables/training/native_runs.csv)

[Seed ranges and source identities](../../results/optimizer_study/tables/training/summary.json)

[Paired loss curves](../../results/optimizer_study/figures/scaling/paired_nll.png)

### Added depth confirmation

All six depth-32 runs completed. All 48 saved checkpoints passed the state audit.
Each optimizer pair has identical initial tensors and all 33 recorded four-rank token streams.
The four predictions were fixed before these runs. No form was refit or selected from depth-32 results.

The primary rule requires absolute prediction error at most 0.01 NLL in every seed.
The table gives signed prediction minus observation for seeds 11, 22 and 33.

| Optimizer | Form | Prediction | Seed 11 error | Seed 22 error | Seed 33 error | Decision |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| adamw | constant | 3.365993 | +0.111891 | +0.060977 | +0.100902 | FAIL |
| adamw | inverse depth | 3.282576 | +0.028474 | -0.022440 | +0.017485 | FAIL |
| adamw | inverse square depth | 3.301103 | +0.047001 | -0.003913 | +0.036012 | FAIL |
| adamw | log depth | 3.252270 | -0.001833 | -0.052746 | -0.012821 | FAIL |
| muon | constant | 3.433501 | +0.101655 | +0.115644 | +0.112722 | FAIL |
| muon | inverse depth | 3.343435 | +0.011589 | +0.025578 | +0.022656 | FAIL |
| muon | inverse square depth | 3.363822 | +0.031975 | +0.045964 | +0.043042 | FAIL |
| muon | log depth | 3.309817 | -0.022029 | -0.008041 | -0.010963 | FAIL |

Every form failed for both optimizers.
The AdamW inverse-depth errors were 0.028474, 0.022440 and 0.017485 in absolute value.
The Muon inverse-depth errors were 0.011589, 0.025578 and 0.022656.
The negative result follows the all-seed rule. A small mean error cannot replace that rule.

![All added-depth prediction residuals](../../results/optimizer_study/figures/depth32/confirmation.png)

The four budget axes retain all original fixed comparison points with observed support.
Depth 32 supports 32 token points, 31 training-FLOP points, 30 total-FLOP points and 31 GPU-time points.
Unsupported points remain marked in the saved output. There is no extrapolation.
All five loss targets remain in the output, including targets that were not reached.

At the final fixed-token budget, Muon minus AdamW NLL at depth 32 is 0.048758.
The paired seed interval is [0.012842, 0.077744]. AdamW is lower in all three seed pairs.
At the last supported original GPU-time point, the difference is -0.000588 with interval [-0.045405, 0.026283].
That time comparison does not distinguish the optimizers under this interval.
The original depth-8, depth-16 and depth-24 endpoint comparisons favor AdamW on all four budget axes.
These endpoint facts do not show dominance at every budget or convergence to different limiting solutions.

Finite training budgets cannot separate a change in limiting depth scaling from a change in approach rate.
The fixed checkpoints and budget curves describe that limitation; they do not resolve it through an asymptotic fit.
Four finite depths and three reused seeds remain insufficient for that claim.

[Complete four-axis confirmation and loss targets](../../results/optimizer_study/depth32_scaling_confirmation.json)

[Independent depth confirmation audit](../../results/optimizer_study/depth32_scaling_confirmation_audit.json)

## Independent local utility result

The original fixed allocation and all required controls completed the test.
The calibration position exponent was 0.5. Selection was frozen before confirmation.
The vector predictor and allocation formula were not refit.
Confirmation used 21 unused test articles, three existing training seeds and two unused source checkpoint measurements.
Each of the 30 confirmation branches completed 64 updates on paired new training tokens.

The gate failed. The candidate had negative own-start NLL gain in all three late-checkpoint seeds.
The table gives initial minus final NLL. A positive value means a decrease in NLL.

| Source step | Seed 11 | Seed 22 | Seed 33 |
| --- | ---: | ---: | ---: |
| 20480 | +0.012484 | +0.006027 | +0.020912 |
| 28672 | -0.005817 | -0.016972 | -0.025147 |

The next table gives candidate minus control gain per GPU second.
Positive values favor the candidate. Every lower paired bound must exceed zero.
The costs include the complete measured feature, update, evaluation and storage work.

| Source step | Control | Mean difference | Lower 95% | Upper 95% |
| --- | --- | ---: | ---: | ---: |
| 20480 | native_muon | +0.00005898 | -0.00024138 | +0.00033845 |
| 20480 | controls | -0.00005473 | -0.00014527 | +0.00003339 |
| 20480 | position:0.5 | -0.00015612 | -0.00033899 | +0.00001302 |
| 28672 | native_muon | +0.00082696 | +0.00039939 | +0.00126318 |
| 28672 | controls | +0.00004499 | -0.00002071 | +0.00010777 |
| 28672 | position:0.5 | +0.00016383 | +0.00001794 | +0.00031456 |

The late-checkpoint rate improved relative to native Muon and the position baseline.
The candidate still had negative own-start gain in every late seed.
A relative gain-rate improvement can occur when the control also loses accuracy.
It cannot replace the positive-gain requirement.

The common-time rule compares absolute NLL, including the different source losses of the native optimizers.
It uses the largest shared observed post-update time at each source checkpoint.
The interpolation uses only the observations after 16 and 64 updates. No branch is extrapolated.
Positive control minus candidate NLL favors the candidate.

| Source step | Common GPU seconds | Control | Mean NLL difference | Lower 95% | Upper 95% |
| --- | ---: | --- | ---: | ---: | ---: |
| 20480 | 15.814610 | native_muon | -0.005412 | -0.014254 | +0.003082 |
| 20480 | 15.814610 | native_adamw | -0.049735 | -0.074038 | -0.025592 |
| 28672 | 15.670411 | native_muon | +0.022510 | +0.012874 | +0.033152 |
| 28672 | 15.670411 | native_adamw | -0.043264 | -0.073440 | -0.017662 |

The candidate failed the absolute-NLL comparison against native AdamW at both checkpoints.
It also failed the early native-Muon comparison.
The local test therefore supplies no basis for a complete-training efficiency claim.
There was no search over another allocation, refresh interval or coupling rule.
The conditional training stage used zero GPU hours.

This negative result applies to this allocation, horizon and model family.
It does not reject every depth-aware optimizer.
The 21 independent articles do not turn repeated checkpoints into new independent training seeds.

![All local utility gate conditions](../../results/optimizer_study/figures/utility/confirmation.png)

[Full local utility result](../../results/optimizer_study/utility_final.json)

[Full state and gate audit](../../results/optimizer_study/utility_final_audit.json)

### Preserved implementation failures

The first pilot stopped during PyTorch import. A local script named queue.py hid the standard-library module.
Module entry points fixed the import path. The failed job and its source archive remain saved.

The module-entry pilot then stopped at the source-state restoration check.
CPU diagnosis showed that the loaded optimizer and checkpoint mapping shared state tensors.
The temporary direction update changed the comparison mapping, although the optimizer itself was restored.
A new launcher made an independent checkpoint snapshot before the unchanged preparation check.
Four CPU regression cases verified both optimizers and rejection of actual model damage.
The snapshot cost is inside the measured preparation time.

The corrected pilot passed all original numerical, memory and cost rules.
All original frozen sources remain unchanged. Separate runtime amendments identify the corrected launchers.
Both failed pilots remain in the cost ledger. Neither produced a scored utility result.
The two implementation corrections did not change the scientific thresholds or the tested allocation.

[Runtime entry amendment](../../configs/optimizer_study/utility/runtime_amendment.json)

[Independent reference amendment](../../configs/optimizer_study/utility/state_reference_amendment.json)

## Interpretation and limits of the common structure

The readout error matrix and the update Gram describe different objects.
For an averaged error vector, its squared norm can be written as C + (A-C)/L.
The equation is an exact expansion of pairwise error inner products.
It does not constrain the layer Jacobians or the chosen parameter directions.

The update Gram instead contains u_i transpose J_i transpose H J_j u_j.
An identity between the two matrices would require an additional relation between error vectors and directional logit responses.
Neither inverse-depth reference supplies that relation for these trained language models.
Scalar NLL further compresses vocabulary information. Vector readouts retain some of that information, but do not measure the parameter Jacobian.

The measured correspondence is therefore conditional on the optimizer configuration, direction family, output metric and selected features.
The Muon prediction gate supports that limited predictive claim on unseen measurements.
The H2 gate supports a relation between model identity, direction identity and local functional structure.
It does not divide the effect into causal percentages or identify one unique physical mechanism.

The earlier representation, direction and interaction explanations all failed their full tests.
The new study does not reverse those failures or prove that one explanation was the original cause.
It supplies optimizer-specific prediction evidence with an independent failure of the tested optimization use.

The added-depth result rejects the precision of the four frozen extrapolators under the stated all-seed criterion.
It does not refute their algebraic decompositions or prove a new depth exponent.
No spectral change in this study establishes a change from ensemble to compositional computation.
Such a claim would need independent functional intervention evidence.

The supported outcome combines limited spectral correspondence with a negative optimization result.
The fixed diagonal rule did not turn the correspondence into a compute advantage.
A broader optimizer claim is not supported by these measurements.

## Resources and reproduction

The table includes all new jobs, failed runs and pilots. Historical study costs are added separately.
The saved budget amendment moves 20 GPU hours from completed native training to added-depth analysis.
It does not increase the 400-hour total or the conditional-stage limit.

| Stage | Actual GPU hours | Effective cap |
| --- | ---: | ---: |
| calibration | 10.911580 | 30 |
| training | 44.229595 | 200 |
| geometry | 8.688014 | 70 |
| scaling | 28.204133 | 50 |
| conditional | 0.000000 | 50 |
| New study total | 92.033322 | 400 including history |
| Prior studies | 21.531069 | Included in total |
| All charged GPU hours | 113.564390 | 400 |

All 86 ledger jobs have terminal exit records. No GPU job remains pending.
All 10,553 archived source entries match their manifest hashes.
All 192 main and added-depth checkpoints have saved finite-state audits.
Thirty local confirmation states and fourteen development states also pass their saved input checks.
The earlier studies retain their original checkpoint identities, reports and numerical amendment.

The resource report retains each job duration, reserved GPU count, sampled utilization, sampled memory and sampled energy.
Its training records retain tokens, throughput, arithmetic estimates, optimizer-state bytes and allocated memory peaks.
Approximate optimizer FLOPs are already part of the training estimate.
Communication and unestimated feature arithmetic remain charged in time.
Sampled utilization is not hardware FLOP utilization.

The sum of new job runtimes is 85,853.55 seconds. This sum is not elapsed calendar study time because some jobs overlap.
No claim of better asymptotic hardware efficiency follows from these small-model timings.
The local frontier includes incremental measurement and storage costs. The research ledger also charges tuning and probes.

[Complete resource report](../../results/optimizer_study/resource_final.json)

[Source archive audit](../../results/optimizer_study/reproduction_audits/20261023T024310/audit.json)

[Machine readable requirement record](../../results/optimizer_study/requirements.json)

