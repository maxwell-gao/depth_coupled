# Prior negative evidence and numerical amendment

MEASURED: The original AdamW study passed its H1 gate at step 16384 and failed at step 32768.
The complete rule required both checkpoints. The complete H1 result therefore remains a failure.
The later error was mainly associated with prediction of the leading Gram eigenvector.
The target was a directional CE-Fisher Gram, not the full Jacobian spectrum.

The original study used nine models at depths 8, 16 and 24, with three seeds per depth.
Its AdamW learning rate was 0.0003 after warmup.
The new matched study uses separate optimizer development and new predictor selection.
It is a new test, not an exact repetition of the original configuration.

[Original H1 report](../../results/summary.md)

[Original H1 analysis](../../results/h1_analysis.json)

## Numerical amendment before the original test

MEASURED: The ninth original calibration probe failed the fixed scale-agreement check.
The queue stopped before primary test measurement or H1 scoring.
The original finite-difference scales were 0.25, 0.5 and 1.0.
The numerical diagnosis compared fp32 and fp64 calculations with an independent fp64 directional derivative.

INFERRED: The diagnosis supported finite-step nonlinearity as the source of that numerical failure.
It did not constitute a scientific rejection of H1.

MEASURED: One amendment changed the measurement precision to fp64 and the scales to 0.001, 0.002 and 0.004.
The scientific gate, test windows, candidate update and control definitions remained fixed.
All 60 replacement probes passed the unchanged 0.05 scale-agreement limit.
Their maximum relative disagreement was 0.00002034.
The original failed probes, original sources, diagnosis and amended freeze remain available.

The repaired measurement still gave the failed complete H1 result.
The numerical repair must not be used to convert that scientific failure into a success.

[Numerical amendment](../../configs/h1_numerics_v2.json)

[Numerical audit](../../results/numerical_audit_v2.json)

## Subsequent mechanism study

MEASURED: The mechanism study reused the nine models and added independent measurements.
Confirmation used checkpoints 12288 and 28672 and eight unused test articles.

| Confirmation rule | Outcome |
| --- | --- |
| H-A representation and vector-information condition | Failed |
| H-B AdamW-specific direction dominance | Failed |
| H-C functional-interaction transfer | Failed |
| Original fixed predictor input-swap replication | Passed |

MEASURED: Changed control inputs increased leading-mode prediction error against the same late target.
The pooled contribution was 0.06385, with paired 95 percent interval [0.05448, 0.07749].
Changed readout inputs reduced that error.
Their contribution was -0.00936, with interval [-0.01329, -0.00511].
These input contributions are distinct from total early-to-late prediction error change.

INFERRED: This result identifies a reproducible failure of the fixed feature-to-geometry mapping.
It does not identify a unique physical cause of target drift.
Input swaps can produce feature combinations outside the fit distribution.
The three failed support rules do not establish universal null effects.

[Mechanism report](../../results/mechanism/report.md)

[Independent input-swap confirmation](../../results/mechanism/confirmed_feature_swap.json)

[Mechanism completion audit](../../results/mechanism/completion_audit.json)

## Relation to the new matched study

The new Muon spectral result does not revise the old failed gate or explain its physical cause.
The new study changes training settings, model trajectories, predictor selection and measurement articles.
Any cross-study comparison must retain these differences.
No ensemble-to-composition transition follows from either study.

The historical charge for both prior studies is 21.531069 GPU hours.
The current 400 GPU-hour account includes that charge.
The source identity record retains ten prior report, result and freeze hashes.

[Prior evidence identities](../../results/optimizer_study/prior_identity.json)

[Current study draft](draft.md)
