# Native training loss and measured cost

MEASURED: At 268435456 training tokens, AdamW had lower validation NLL than Muon in all nine matched pairs.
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
The complete research ledger must include those costs.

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

[Main research draft](draft.md)
