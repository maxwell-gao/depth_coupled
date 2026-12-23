"""Assemble the final report from audited results and the saved methods draft."""
import csv
import datetime
import json
from pathlib import Path

from depthresearch.optimizer_study.analysis_io import digest

ROOT = Path('results/optimizer_study')
DOCS = Path('docs/optimizer_study')


def link(label, path):
    return f'[{label}](../../results/optimizer_study/{path})'


def main():
    depth = json.loads((ROOT / 'depth32_scaling_confirmation.json').read_text())
    utility = json.loads((ROOT / 'utility_final.json').read_text())
    resources = json.loads((ROOT / 'resource_final.json').read_text())
    assert json.loads((ROOT / 'depth32_scaling_confirmation_audit.json').read_text())['passed']
    assert json.loads((ROOT / 'utility_final_audit.json').read_text())['passed_audit']
    assert utility['pass'] is False and utility['full_training_allowed'] is False
    assert not resources['pending_jobs'] and resources['within_total_limit']
    draft = (DOCS / 'draft.md').read_text()
    body = draft[draft.index('## Methods and prior evidence'):draft.index('## Remaining confirmation results')]
    body = body.replace('Depth-32 confirmation, local utility results and the final resource audit remain pending.\n', '')
    overview = '''# Inverse depth scaling and optimizer dependent functional geometry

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

'''
    sections = ['## Native training and finite budget scaling\n']
    native = (DOCS / 'native_training.md').read_text()
    native = native[native.index('MEASURED:'):native.index('[Main research draft]')]
    sections.append(native.replace('MEASURED: ', '').replace('The complete research ledger must include those costs.', 'The complete research ledger includes those costs.'))
    sections.append('''### Added depth confirmation

All six depth-32 runs completed. All 48 saved checkpoints passed the state audit.
Each optimizer pair has identical initial tensors and all 33 recorded four-rank token streams.
The four predictions were fixed before these runs. No form was refit or selected from depth-32 results.

The primary rule requires absolute prediction error at most 0.01 NLL in every seed.
The table gives signed prediction minus observation for seeds 11, 22 and 33.

| Optimizer | Form | Prediction | Seed 11 error | Seed 22 error | Seed 33 error | Decision |
| --- | --- | ---: | ---: | ---: | ---: | --- |
''')
    for family, forms in depth['primary_final_tokens'].items():
        for form, item in forms.items():
            errors = item['signed_prediction_minus_observed']['per_seed']
            status = 'PASS' if item['all_three_absolute_errors_at_most_0_01'] else 'FAIL'
            sections.append(f'| {family} | {form.replace("_", " ")} | {item["prediction"]:.6f} | {errors[0]:+.6f} | {errors[1]:+.6f} | {errors[2]:+.6f} | {status} |\n')
    sections.append('''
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

''')
    sections.append(link('Complete four-axis confirmation and loss targets', 'depth32_scaling_confirmation.json')+'\n\n')
    sections.append(link('Independent depth confirmation audit', 'depth32_scaling_confirmation_audit.json')+'\n\n')
    sections.append('''## Independent local utility result

The original fixed allocation and all required controls completed the test.
The calibration position exponent was 0.5. Selection was frozen before confirmation.
The vector predictor and allocation formula were not refit.
Confirmation used 21 unused test articles, three existing training seeds and two unused source checkpoint measurements.
Each of the 30 confirmation branches completed 64 updates on paired new training tokens.

The gate failed. The candidate had negative own-start NLL gain in all three late-checkpoint seeds.
The table gives initial minus final NLL. A positive value means a decrease in NLL.

| Source step | Seed 11 | Seed 22 | Seed 33 |
| --- | ---: | ---: | ---: |
''')
    for step in (20480, 28672):
        values = [utility['candidate_nll_gain_per_seed'][f'{step}:{seed}'] for seed in (11,22,33)]
        sections.append(f'| {step} | {values[0]:+.6f} | {values[1]:+.6f} | {values[2]:+.6f} |\n')
    sections.append('''
The next table gives candidate minus control gain per GPU second.
Positive values favor the candidate. Every lower paired bound must exceed zero.
The costs include the complete measured feature, update, evaluation and storage work.

| Source step | Control | Mean difference | Lower 95% | Upper 95% |
| --- | --- | ---: | ---: | ---: |
''')
    for key, value in utility['gain_per_gpu_second_comparisons'].items():
        step, method = key.split(':',1)
        sections.append(f'| {step} | {method} | {value["mean"]:+.8f} | {value["lower"]:+.8f} | {value["upper"]:+.8f} |\n')
    sections.append('''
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
''')
    for step, item in utility['matched_time'].items():
        for method, value in item['comparisons'].items():
            sections.append(f'| {step} | {item["gpu_seconds"]:.6f} | {method} | {value["mean"]:+.6f} | {value["lower"]:+.6f} | {value["upper"]:+.6f} |\n')
    sections.append('''
The candidate failed the absolute-NLL comparison against native AdamW at both checkpoints.
It also failed the early native-Muon comparison.
The local test therefore supplies no basis for a complete-training efficiency claim.
There was no search over another allocation, refresh interval or coupling rule.
The conditional training stage used zero GPU hours.

This negative result applies to this allocation, horizon and model family.
It does not reject every depth-aware optimizer.
The 21 independent articles do not turn repeated checkpoints into new independent training seeds.

![All local utility gate conditions](../../results/optimizer_study/figures/utility/confirmation.png)

''')
    sections.append(link('Full local utility result', 'utility_final.json')+'\n\n'+link('Full state and gate audit', 'utility_final_audit.json')+'\n\n')
    sections.append('''### Preserved implementation failures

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

''')
    sections.append(link('Runtime entry amendment', '../../configs/optimizer_study/utility/runtime_amendment.json').replace('../../results/optimizer_study/../../configs/','../../configs/')+'\n\n')
    sections.append('[Independent reference amendment](../../configs/optimizer_study/utility/state_reference_amendment.json)\n\n')
    sections.append('''## Interpretation and limits of the common structure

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
''')
    for stage, value in resources['stages'].items():
        sections.append(f'| {stage} | {value["completed_gpu_hours"]:.6f} | {value["limit_gpu_hours"]} |\n')
    sections.append(f'| New study total | {resources["completed_new_gpu_hours"]:.6f} | 400 including history |\n')
    sections.append(f'| Prior studies | {resources["historical_gpu_hours"]:.6f} | Included in total |\n')
    sections.append(f'| All charged GPU hours | {resources["total_charged_and_reserved_gpu_hours"]:.6f} | 400 |\n\n')
    sections.append('''All 86 ledger jobs have terminal exit records. No GPU job remains pending.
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

''')
    sections.append(link('Complete resource report', 'resource_final.json')+'\n\n')
    sections.append(link('Source archive audit', 'reproduction_audits/20261023T024310/audit.json')+'\n\n')
    sections.append(link('Machine readable requirement record', 'requirements.json')+'\n\n')
    internal = ['## Measured internal error structure\n\n',
                'Muon has lower scalar and vector covariance C/A than AdamW in each final-checkpoint and depth mean.\n',
                'Scalar diagonal variation is higher for Muon in each of those six comparisons.\n',
                'These are descriptive paired summaries, with no new confirmation gate.\n',
                'They do not establish that C/A causes either spectral prediction success or depth scaling.\n\n',
                '| Optimizer | Depth | Step | Scalar C/A | Vector C/A | Scalar diagonal variation | Vector diagonal variation |\n',
                '| --- | ---: | ---: | ---: | ---: | ---: | ---: |\n']
    readouts = json.loads((ROOT / 'figures/readouts/plot_data.json').read_text())
    for row in readouts['groups']:
        if row['role'] != 'final':
            continue
        values = [row['statistics'][key]['mean'] for key in (
            'scalar_covariance.C_over_A', 'vector_covariance.C_over_A',
            'scalar_covariance.diagonal_coefficient_of_variation',
            'vector_covariance.diagonal_coefficient_of_variation')]
        internal.append(f'| {row["family"]} | {row["depth"]} | {row["step"]} | ' + ' | '.join(f'{v:.6f}' for v in values) + ' |\n')
    internal.append('\nEach mean uses three seeds and sixteen articles per seed.\n')
    internal.append('The final checkpoints use matched articles. Fit and selection roles use other fixed articles.\n')
    internal.append('The figure therefore keeps role labels and does not join different article pools with lines.\n')
    internal.append('Bars show the range across seed means. They are not confidence intervals.\n\n')
    internal.append('![Scalar and vector internal error structure](../../results/optimizer_study/figures/readouts/structure.png)\n\n')
    internal.append(link('All 1728 article readout records and paired summaries', 'readout_description.json')+'\n\n')
    text = overview + body + '\n' + ''.join(internal) + ''.join(sections)
    target = DOCS / 'report.md'
    with target.open('x') as handle:
        handle.write(text)
    names = ['depth32_scaling_confirmation.json', 'depth32_scaling_confirmation_audit.json',
             'utility_final.json', 'utility_final_audit.json', 'resource_final.json',
             'spectral_final_audit.json', 'spectral_selection_audit.json',
             'data_isolation_audit.json', 'readout_description.json', 'figures/readouts/plot_data.json', 'reproduction_audits/20261023T024310/audit.json']
    paths = [ROOT / p for p in names] + [DOCS / p for p in ('draft.md','native_training.md','prior_evidence.md')] + [Path(__file__)]
    result = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
              'report_sha256': digest(target), 'input_sha256': {str(p):digest(p) for p in paths},
              'scope':'Final report assembled from audited results. Final requirement review remains separate.'}
    (ROOT / 'report_material/final_report_sources.json').write_text(json.dumps(result, indent=2)+'\n')
    print(target, len(text.splitlines()), 'lines')


if __name__ == '__main__':
    main()
