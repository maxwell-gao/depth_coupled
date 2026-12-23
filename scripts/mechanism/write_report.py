"""Build the final evidence report from completed, audited results."""
import json
from pathlib import Path
import numpy as np
root=Path('results/mechanism')
a=json.loads((root/'analysis.json').read_text());f=json.loads((root/'confirmed_feature_swap.json').read_text());s=json.loads((root/'stage1.json').read_text());cost=json.loads((root/'cost.json').read_text());audit=json.loads((root/'completion_audit.json').read_text());supp=json.loads((root/'supplement.json').read_text())
assert audit['passed']

def ci(v):
    low,high=v.get('ci95',[v.get('lower'),v.get('upper')])
    return f"{v['mean']:+.5f} [{low:+.5f}, {high:+.5f}]"

def table(fields,source=None):
    source=a['intervals']['confirmation'] if source is None else source
    text='\n| Measurement | All depths: mean [95% interval] | Depth 24: mean [95% interval] |\n|---|---:|---:|\n'
    for field,label in fields:text+=f"| {label} | {ci(source['None'][field])} | {ci(source['24'][field])} |\n"
    return text

states={k:('PASS' if v else 'FAIL') for k,v in a['gates'].items()}
text='''# Why spectral transfer failed

The study identified a reproducible failure in the original predictor's use of changing control features. It did not identify a unique physical mechanism among representation drift, optimizer direction drift, and functional regime change.

The original H1 result remains a failure. This study did not change that gate, train a new model, tune a learning-rate schedule, or develop an optimizer.

'''
text+='MEASURED: The new confirmation tests gave these results:\n\n'
labels={'H-A_vector_information_condition':'H-A: vector-information condition','H-B_AdamW_specific_direction_dominance':'H-B: AdamW-specific direction dominance','H-C_interaction_transfer':'H-C: functional-interaction transfer'}
for k,v in states.items():text+=f'- {labels[k]}: **{v}**.\n'
text+=f"- Replication of the original fixed predictor's feature-swap result: **{'PASS' if f['replication_pass'] else 'FAIL'}**.\n"
if not any(a['gates'].values()):
    text+='\nINFERRED: None of the three proposed mechanisms met its full support rule. The result is a scoped negative result for these explanations and tests. It does not prove that representations, directions, or functional dependencies never matter.\n'
if f['replication_pass']:
    text+='\nMEASURED: A narrower explanation did replicate. Late control features moved the original fixed predictor away from the late target. Late readout features reduced that error. The control group contains gradient norms, update norms, weight spectra, and a Fisher-trace proxy. Thus the original failure cannot be described simply as readout information becoming useless.\n\nINFERRED: This identifies a failure in the fixed feature-to-geometry mapping. It does not by itself identify a physical cause of the change in true update geometry. Input swaps can create feature combinations outside the fit distribution.\n'
else:
    text+='\nMEASURED: The exploratory feature-swap signs did not pass their independent replication rule. They are retained as an exploratory finding only.\n'
text+='''
## What changed in the original experiment

MEASURED: The analysis paired the same seed, depth, update batch, and article at steps 16,384 and 32,768. All matrices used matched Transformer groups and trace normalization. Leading-mode distance is one minus squared eigenvector overlap. It is unchanged by an eigenvector sign flip.
'''
text+=table([('target_mode_drift','True Gram leading-mode movement'),('prediction_mode_drift','Frozen predicted leading-mode movement'),('readout_mode_drift','NLL covariance leading-mode movement'),('early_error','Early prediction error'),('late_error','Late prediction error'),('early_prediction_late_error','Early prediction scored against late target'),('target_matrix_distance','Relative target matrix distance')],s['intervals'])
text+='''
MEASURED: Across depths, mean effective rank rose from 4.39 to 5.36. Mean leading-eigenvalue share fell from 0.582 to 0.523. The minimum relative leading gap remained 0.414 early and 0.381 late. Full eigenvalues, top-two principal angles, gaps, and per-depth results are retained in `stage1.json` and `stage1_supplement.json`.

INFERRED: The true target moved. The fixed predictor also changed in a way that increased its late error. Nearly tied target eigenvalues do not explain the original failure. The leading scalar readout-covariance mode moved much less than the target mode. This observation alone does not identify a physical cause.

The original-data input swap held the late target fixed. Its symmetric two-factor decomposition assigned +0.05795 of mode error to changed controls and -0.01041 to changed readouts. Those original test data were used only for exploration. The same test was then frozen for new data, before confirmation began.

## New confirmation and input attribution

MEASURED: Discovery used steps 16,384 and 32,768 on eight new calibration articles. Confirmation used previously unmeasured steps 12,288 and 28,672 on eight unused test articles. All nine models were reused. Fits used depths 8 and 16 and the other two seeds. Depth 24 and the evaluated seed were absent from each fit. Two new training batches supplied directions. Each article had one fixed 128-token window.

The input-attribution replication used the unchanged original predictor coefficients. It did not fit a replacement predictor. Positive contributions increase error against the same late target; negative contributions reduce error.
'''
text+=table([('0_original_candidate_mode_error','Original fixed predictor: new early error'),('1_original_candidate_mode_error','Original fixed predictor: new late error'),('original_mode_error_change','New late error minus new early error')])
text+='\nThe following input contributions use the same late target for every hybrid prediction. They are distinct from the total early-to-late error change above.\n'
text+=table([('control_contribution','Changed control inputs'),('readout_contribution','Changed readout inputs'),('total_error_change','Total input-change effect')],f['intervals'])
text+='\n![Target and predictor changes](figures/transfer_failure.png)\n'
text+='''
## H-A: representation and readout explanation

MEASURED: The study compared residual states, swapped final normalization and unembedding maps, and measured scalar NLL covariance, full probability-error Grams, and Fisher logit-difference Grams. The readout swap changed only the diagnostic map, not the model input embedding. CKA below is a representation similarity measure. It is not a measure of task information.
'''
text+=table([('representation_cka_distance','Mean residual CKA distance'),('scalar_mode_drift','Scalar NLL covariance mode movement'),('vector_mode_drift','Probability-error Gram mode movement'),('head_only_mode_drift','Readout-map-only covariance mode movement'),('state_only_mode_drift','Residual-state-only covariance mode movement'),('1_adam_scalar_minus_vector','Late scalar error minus vector error'),('1_adam_position_minus_vector','Late position error minus vector error'),('representation_drift_mse_improvement','Depth-only squared error minus representation-model squared error')])
text+='''
The last three rows are held-out prediction tests. Positive values favor the added information. The matrix predictors used one fixed ridge penalty and the same position features. The scalar and vector predictors differ in their error-Gram features. Matrix predictors fit only the early discovery checkpoint. No predictor was selected from confirmation performance.

INFERRED: Scalar true-token NLL necessarily discards output-direction information. That mathematical fact is not enough to explain this failure. The vector-information test must improve independent prediction. A changed representation, a changed readout map, and a successful explanation of target drift are different claims. The reported H-A gate tests a necessary vector-information condition; it is not sufficient by itself to establish readout drift as a cause.

## H-B: optimizer direction explanation

MEASURED: Every Transformer-group direction was normalized to norm 0.1 for the physical comparison. The experiment crossed early and late models with early and late AdamW or negative-gradient directions. Two random directions stayed fixed in parameter coordinates. The table uses fixed early output probabilities, so output-metric drift cannot account for these contrasts.
'''
text+=table([('fixed_adam_direction_effect','AdamW: change direction, mean of both models'),('fixed_adam_model_effect','AdamW: change model, mean of both direction sources'),('fixed_sgd_direction_effect','SGD: change direction'),('fixed_sgd_model_effect','SGD: change model'),('fixed_random0_drift','Random draw 1: change model'),('fixed_random1_drift','Random draw 2: change model'),('fixed_adam_direction_minus_model_0','AdamW direction effect minus model effect, first contrast'),('fixed_adam_direction_minus_model_1','AdamW direction effect minus model effect, second contrast'),('fixed_adam_minus_sgd_drift','AdamW natural trajectory drift minus SGD drift'),('fixed_adam_minus_random_drift','AdamW natural trajectory drift minus mean random drift'),('direction_drift_mse_improvement','Depth-only squared error minus direction-model squared error')])
text+='''
MEASURED: With the early Fisher metric fixed, the mean model-swap effect was 0.06995 along fixed AdamW directions, versus 0.00558 along fixed SGD directions. The mean AdamW direction-swap effect was 0.04619. Thus the geometry was more sensitive along AdamW directions, but a change in direction alone was not the main explanation. These are measurements of selected directions, not the full Jacobian.

The complete H-B rule required both direction-minus-model contrasts and both direction-family contrasts to be positive with intervals excluding zero, pooled and at depth 24. Effects can interact. Their mean values are not an additive causal decomposition. The final drift-prediction row uses counterfactual Gram measurements, including normalized natural conditions from the same pair. It is a conditional diagnostic, not an independent readout-only prediction of unknown geometry or a cheap optimizer feature.

![Direction and model interventions](figures/direction_model_effects.png)

MEASURED: The analysis also reconstructs the original direction magnitudes by diagonal congruence. This separates orientation from magnitude. Local-metric results and all prediction results for SGD and both random draws are retained in the analysis and supplement. The table below shows the natural trajectory under each main condition.
'''
text+=table([('local_adam_raw_drift','Actual AdamW magnitudes, local metric'),('local_adam_drift','Equal AdamW magnitudes, local metric'),('fixed_adam_drift','Equal AdamW magnitudes, fixed metric'),('local_sgd_raw_drift','Raw SGD magnitudes, local metric'),('local_sgd_drift','Equal SGD magnitudes, local metric')])
text+='\nMEASURED: The next table directly compares prediction-error changes across direction families. Positive values mean that the new frozen predictor has more leading-mode error at the late confirmation checkpoint. These predictors fit early discovery data; they are distinct from the original H1 predictor. The full early and late errors, including position controls, are retained in the supplement.\n'
text+=table([(family+'_'+method+'_error_change',family+' with '+method+' features: late minus early error') for family in ('adam','sgd','random0','random1') for method in ('scalar','vector')],supp['direction_prediction_change_intervals'])
text+='\nMEASURED: The new scalar predictor improved on AdamW targets from mean mode error 0.12822 early to 0.05995 late. It had much larger errors on SGD targets (0.57823 to 0.58920) and random targets (about 0.70 to 0.72). Less geometric movement therefore did not imply better cross-seed predictability. The original predictor instead worsened from 0.08160 to 0.15371. The new predictors differ in both features and fit checkpoint, so this comparison does not isolate which change explains their better late score. It does show that the original failure is not an intrinsic loss of all late-stage predictability.\n'
text+='''
INFERRED: These tests concern selected directions in matched parameter coordinates. They do not establish stability or instability of the full Jacobian. Only two random draws were used. Reparameterization and direction-model compensation can affect a fixed-coordinate intervention. A feature-swap effect from optimizer-related controls does not establish AdamW-specific physical dominance.

## H-C: functional explanation

MEASURED: The study reduced residual increments by 10 percent, separately and jointly, for six fixed adjacent or distant layer pairs. It measured the mixed logit response under the CE Fisher metric. The interaction ratio is mixed-response energy divided by the sum of the two single-response energies.
'''
text+=table([('interaction_early','Early interaction ratio'),('interaction_late','Late interaction ratio'),('interaction_change','Late minus early interaction ratio'),('interaction_relative_change','Relative interaction change'),('interaction_drift_mse_improvement','Depth-only squared error minus interaction-model squared error')])
text+='''
MEASURED: Interaction change improved drift prediction at depth 24, with squared-error improvement +0.000443 and interval [+0.000144, +0.000818]. This positive subgroup result is retained. The pooled improvement was -0.000034 with an interval crossing zero, and the depth-24 interaction change itself was uncertain. Thus the full rule failed.

The support rule required a consistent interaction change across seeds and better held-out prediction of Gram-mode drift, both pooled and at depth 24. The interaction predictor fit only the discovery pair, at depths 8 and 16, excluding the evaluated seed. A changed interaction ratio alone is not an explanation of spectral drift.

INFERRED: These interventions measure a finite residual dependency. One intervention size was tested. The interaction ratio uses the local Fisher metric, so its change can include output-probability changes as well as mixed-response changes. They do not identify an ensemble-to-composition transition. No such transition is claimed.

![Held-out explanation tests](figures/held_out_explanations.png)

## Evidence retained and limits

MEASURED: All planned positive, negative, and conflicting results are retained. The full analysis includes every tested direction family, both Fisher metrics, all seeds and depths, per-metric prediction errors, and all support rules. `supplement.json` includes the inverse-depth proxy moments A and C, their difference and ratio, readout-to-final KL, residual increment spectra, direct readout alignment, and true Gram spectra. These are secondary measurements, not a selected new success criterion.

The original H1 design used different articles, two windows per article, and different direction batches. The new experiment tests transfer to new measurements. It is not an exact repetition of the original scores. Only three model seeds, eight articles per split, one discovery pair, and one confirmation pair were tested. The models are small and partially trained on one corpus. Bootstrap intervals resample seeds and then articles. Matrix entries and repeated directions are not extra independent seeds. Four articles share each fixed direction batch. Intervals are conditional on those two batches and do not estimate broad uncertainty over optimizer directions. Individual intervals do not provide simultaneous coverage for all secondary measurements.

A negative support gate can reflect uncertainty or a failed explanation. It is not proof of a universal null. The code and report preserve that distinction. The study did not search for another feature set, penalty, direction normalization, intervention size, or optimizer after confirmation.

## Numerical validity, resources, and reproduction

'''
text+=f"MEASURED: All 18 model pairs passed the numerical rule. The audit checked {audit['gram_matrices_checked']:,} Gram matrices and {audit['checkpoint_identities_and_finite_states']} checkpoint identities and finite states. Maximum relative finite-difference disagreement was {audit['max_relative_fd_disagreement']:.3g}, against the fixed 0.05 limit. All new test articles were absent from the original probes. Both analysis runs produced identical JSON hashes.\n\n"
text+=f"The new study used **{cost['new_study_gpu_hours']:.6f} GPU-hours** against its 12 GPU-hour cap. This includes the calibration pilot. Prior plus new use was **{cost['cumulative_gpu_hours']:.6f} GPU-hours**. No new training was run. Peak main-probe PyTorch allocation was **{cost['peak_allocated_gpu_bytes']:,} bytes**. Estimated main-plus-pilot arithmetic was **{cost['estimated_main_flops']+cost['estimated_pilot_flops']:.4g} FLOPs**. This estimate omits the documented eigensolver, CKA, optimizer-elementwise, and reduction terms. GPU time includes those operations, startup, synchronization, output writes, and cleanup. CPU analysis is separate.\n\n"
text+='''MEASURED: Twenty software tests passed, followed by three additional analysis checks. They include comparison with an independent forward-mode JVP, parameter restoration, direction normalization, diagonal magnitude reconstruction, factorial identity controls, and lack of held-out target leakage. The original H1 reports, numerical history, frozen sources, and audit hashes are unchanged.

Run from the repository root. Use a fresh analysis output path.

```sh
OMP_NUM_THREADS=4 .venv/bin/python scripts/mechanism/analyze.py --out /tmp/mechanism_recheck.json
OMP_NUM_THREADS=4 .venv/bin/python scripts/mechanism/audit.py
```

The main evidence is [the full analysis](analysis.json), [the feature-swap replication](confirmed_feature_swap.json), [the completion audit](completion_audit.json), [the cost account](cost.json), and [the methods and reference assessment](methods.md). The original study remains in [the H1 report](../summary.md). The new plans and timestamped freezes are in `configs/mechanism/`. Each probe job retains source snapshots, checkpoint hashes, raw matrices, sampled responses, commands, telemetry, and exits.

The present evidence does not authorize a return to an inverse-depth optimizer claim. A stable predictive relation and a separate end-to-end cost test would still be required.
'''
(root/'report.md').write_text(text)
print(root/'report.md')
