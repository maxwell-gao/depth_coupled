"""Record the final scope review with explicit evidence and stopping rules."""
import datetime
import json
from pathlib import Path

from depthresearch.optimizer_study.analysis_io import digest

ROOT = Path('results/optimizer_study')


def main():
    audit = json.loads((ROOT / 'completion_audit.json').read_text())
    assert audit['passed'] and len(audit['checkpoint_sha256']) == 192 and len(audit['matched_pairs']) == 12
    report = Path('docs/optimizer_study/report.md')
    assert audit['evidence_sha256'][str(report)] == digest(report)
    groups = [
        ('primary_scope', 'Report conditional correspondence, learned model effects, direction effects and their interaction. Preserve the earlier negative studies. Do not assume an improved optimizer exists.',
         'functional_geometry_and_heldout_prediction', ['docs/optimizer_study/report.md','docs/optimizer_study/prior_evidence.md']),
        ('fresh_models', 'Train fresh AdamW and Muon models at depths 8, 16 and 24 with three seeds. Never substitute AdamW-trained weights for Muon-trained weights.',
         'fresh_matched_training', ['results/optimizer_study/main_training_complete.json','configs/optimizer_study/initial_plan.json']),
        ('matched_conditions', 'Match initial parameter values, token order, width, tokenizer, context, data splits and evaluation within optimizer pairs.',
         'fresh_matched_training', ['results/optimizer_study/completion_audit.json']),
        ('muon_and_auxiliary_groups', 'Use the documented Muon matrix normalization and supported auxiliary optimizer. Record group settings and actual update norms.',
         'fixed_sources_and_amendments', ['src/depthresearch/optimizer_study/optim.py','references/optimizer_study/manifest.json','results/optimizer_study/tables/training/native_runs.csv']),
        ('equal_development', 'Tune both optimizer families on separate development resources. Preserve every candidate and fix settings before the main grid.',
         'equal_development', ['results/optimizer_study/development_completion_audit.json','results/optimizer_study/development_selection.json']),
        ('complete_states', 'Save full model and optimizer states at predefined training steps and verify numerical validity.',
         'fresh_matched_training', ['results/optimizer_study/completion_audit.json']),
        ('added_depth', 'Add a fourth depth only after the fixed condition and cost pilots. Freeze all four predictions before the new-depth runs.',
         'depth_scaling_and_conditional_stop', ['configs/optimizer_study/depth32/confirmation_protocol.json','results/optimizer_study/depth32_scaling_confirmation_audit.json']),
        ('directional_gram', 'Measure each layer group effect on final logits and form directional CE-Fisher Grams, spectra, dominant spaces, rank and cross-layer coupling.',
         'functional_geometry_and_heldout_prediction', ['results/optimizer_study/geometry_complete.json','results/optimizer_study/direction_description.json','results/optimizer_study/summaries/spectral.json']),
        ('native_and_diagnostic_directions', 'Use actual saved AdamW and Muon directions, raw gradients and controlled random directions. Separate native from transplanted directions.',
         'functional_geometry_and_heldout_prediction', ['configs/optimizer_study/initial_plan.json','results/optimizer_study/tables/directions/all_conditions.csv','docs/optimizer_study/report.md']),
        ('controlled_metric_and_scale', 'Use common output Fisher and matched parameter norms for orientation tests. Retain natural magnitudes and native metrics separately.',
         'functional_geometry_and_heldout_prediction', ['results/optimizer_study/direction_description.json','results/optimizer_study/tables/directions/summary.json']),
        ('optimizer_identity_and_progress', 'Test identity predictions after depth and progress controls. Retain model, direction and interaction alternatives and all factorial cells.',
         'functional_geometry_and_heldout_prediction', ['results/optimizer_study/spectral_final_audit.json','results/optimizer_study/tables/h2_gate_comparisons.csv','docs/optimizer_study/report.md']),
        ('readout_definition', 'Use a fixed documented intermediate readout. Measure scalar NLL and vector-valued probability error statistics.',
         'functional_geometry_and_heldout_prediction', ['results/optimizer_study/readout_description.json','docs/optimizer_study/report.md']),
        ('heldout_prediction', 'Fit without the held seed and depth 24. Select on separate checkpoints and articles before final evaluation. Retain unseen checkpoints and text.',
         'functional_geometry_and_heldout_prediction', ['configs/optimizer_study/spectral_protocol.json','results/optimizer_study/spectral_selection.json','results/optimizer_study/spectral_selection_audit.json']),
        ('all_spectral_controls', 'Compare constant, depth, position, gradient norm, update norm, weight spectrum, local sharpness, control-only and shuffled-readout methods.',
         'functional_geometry_and_heldout_prediction', ['configs/optimizer_study/spectral_protocol.json','results/optimizer_study/tables/h1_gate_comparisons.csv']),
        ('equal_fit_budget', 'Keep the same ridge penalty, training-only standardization, weighting and selection rules. Freeze before final scoring.',
         'fixed_sources_and_amendments', ['configs/optimizer_study/spectral_protocol.json','results/optimizer_study/spectral_selection.json','docs/optimizer_study/report.md']),
        ('depth_error_structure', 'Describe optimizer-dependent internal prediction error structure by depth and training stage without treating the algebraic identity as a scaling proof.',
         'functional_geometry_and_heldout_prediction', ['results/optimizer_study/readout_description.json','results/optimizer_study/figures/readouts/plot_data.json','docs/optimizer_study/report.md']),
        ('all_depth_forms', 'Retain constant, inverse depth, inverse-square depth and logarithmic forms. Do not select a preferred form from test outcomes.',
         'depth_scaling_and_conditional_stop', ['results/optimizer_study/scaling_analysis.json','results/optimizer_study/depth32_scaling_confirmation.json','results/optimizer_study/figures/depth32/all_seed_residuals.csv']),
        ('tokens_and_compute', 'Compare validation NLL at fixed tokens and cumulative training FLOPs. Also retain training plus evaluation FLOPs and measured GPU time.',
         'depth_scaling_and_conditional_stop', ['results/optimizer_study/tables/scaling/paired_optimizer_nll.csv','results/optimizer_study/depth32_scaling_confirmation.json','docs/optimizer_study/report.md']),
        ('finite_budget_limits', 'Assess progress and common loss targets. Do not infer an asymptotic exponent or equal limiting solutions from finite horizons.',
         'depth_scaling_and_conditional_stop', ['results/optimizer_study/tables/scaling/all_loss_targets.csv','results/optimizer_study/depth32_scaling_confirmation.json','docs/optimizer_study/report.md']),
        ('training_memory_and_cost', 'Include state memory, extra matrix arithmetic, communication, probes, synchronization and checkpoint overhead. Keep estimates distinct from hardware execution.',
         'budget_and_reproduction', ['results/optimizer_study/resource_final.json','results/optimizer_study/tables/training/summary.json','docs/optimizer_study/report.md']),
        ('local_intervention_entry', 'Open only a fixed local diagonal test after confirmed H1 or predictive H2 structure. Retain tuned native and simple layerwise controls.',
         'depth_scaling_and_conditional_stop', ['configs/optimizer_study/utility/design.json','results/optimizer_study/utility_selection_freeze.json','results/optimizer_study/utility_final.json']),
        ('independent_utility', 'Use unused articles and checkpoint measurements. Select only the position baseline on development data. Include complete incremental cost.',
         'depth_scaling_and_conditional_stop', ['results/optimizer_study/utility_final_audit.json','results/optimizer_study/utility_pilot_audit.json','configs/optimizer_study/utility/execution.json']),
        ('full_training_stop', 'Proceed to full intervention training only after local utility passes. Compare all four required baselines if that stage opens. Stop after a failed efficiency gate.',
         'depth_scaling_and_conditional_stop', ['results/optimizer_study/conditional_gate.json','results/optimizer_study/utility_final.json','results/optimizer_study/resource_final.json']),
        ('coupling_stop', 'Do not search over cross-layer coupling or another allocation after the fixed diagonal utility gate fails.',
         'depth_scaling_and_conditional_stop', ['results/optimizer_study/utility_runtime_complete.json','results/optimizer_study/gpu_ledger.jsonl','docs/optimizer_study/report.md']),
        ('budget', 'Charge all new training, probes, failures and optimizer tests within 400 GPU hours, including history. Retain the allowed stage transfer.',
         'budget_and_reproduction', ['results/optimizer_study/resource_final.json','configs/optimizer_study/depth32/confirmation_budget.json']),
        ('pilots_and_limits', 'Use cost and memory pilots before full stages. Reserve hard job limits and stop when projected cost fails.',
         'budget_and_reproduction', ['configs/optimizer_study/initial_plan.json','configs/optimizer_study/depth32/pilot_protocol.json','configs/optimizer_study/utility/execution.json','results/optimizer_study/utility_pilot_audit.json']),
        ('hardware_and_throughput', 'Measure hardware utilization, duration, throughput and peak memory. Do not identify estimated FLOPs with device execution cost.',
         'budget_and_reproduction', ['results/optimizer_study/resource_final.json','docs/optimizer_study/native_training.md']),
        ('clustered_uncertainty', 'Keep paired optimizers, checkpoints, documents and repeated windows together. State the three-seed and fixed-direction limits.',
         'functional_geometry_and_heldout_prediction', ['configs/optimizer_study/spectral_protocol.json','results/optimizer_study/utility_final.json','docs/optimizer_study/report.md']),
        ('scope_of_geometry', 'Distinguish directional spectra from full Jacobian spectra. Do not claim a functional depth regime transition from geometry alone.',
         'report_and_layout', ['docs/optimizer_study/report.md','docs/optimizer_study/prior_evidence.md']),
        ('theory_and_references', 'Read mathematical definitions and limitations in both inverse-depth papers, Muon, Heavy-Tail, sharpness disparity, SOAP and BuPO. Keep BuPO as related work.',
         'report_and_layout', ['results/optimizer_study/report_material/inverse_depth_reference_check.json','results/optimizer_study/report_material/optimizer_reference_check.json','docs/optimizer_study/report.md']),
        ('before_experiment_records', 'State the hypothesis, expected measurement, failure rule, controls and cost estimate before each scientific phase.',
         'fixed_sources_and_amendments', ['configs/optimizer_study/initial_plan.json','configs/optimizer_study/spectral_protocol.json','configs/optimizer_study/scaling_protocol.json','configs/optimizer_study/depth32/confirmation_protocol.json','configs/optimizer_study/utility/design.json']),
        ('after_experiment_records', 'Check validity, required controls and uncertainty. Preserve positive and negative findings and decide whether the next stage is justified.',
         'depth_scaling_and_conditional_stop', ['results/optimizer_study/spectral_final_audit.json','results/optimizer_study/depth32_scaling_confirmation_audit.json','results/optimizer_study/utility_final_audit.json','docs/optimizer_study/report.md']),
        ('no_changed_failed_gate', 'Do not alter failed scientific confirmation rules or perform an unlimited search. Preserve implementation failures and their separate reviewed corrections.',
         'fixed_sources_and_amendments', ['configs/optimizer_study/utility/runtime_amendment.json','configs/optimizer_study/utility/state_reference_amendment.json','results/optimizer_study/utility_final_audit.json']),
        ('reproduction', 'Retain source files, complete checkpoints, exact configurations, package lists, hardware records and run commands.',
         'budget_and_reproduction', ['results/optimizer_study/reproduction_audits/20261023T024310/audit.json','results/optimizer_study/completion_audit.json','pyproject.toml']),
        ('plain_technical_english_and_layout', 'Use short direct technical English, define scientific terms, review claims and links, retain the src layout and enforce direct file limits.',
         'report_and_layout', ['docs/optimizer_study/report.md','pyproject.toml','results/optimizer_study/completion_audit.json']),
    ]
    rows=[]
    for name,requirement,key,paths in groups:
        assert audit['checks'][key]['verified']
        assert all(Path(p).is_file() for p in paths), (name,paths)
        status='verified'
        outcome='The linked audit and report cover the stated scope.'
        if name in {'full_training_stop','coupling_stop'}:
            status='stopped_by_failed_gate'
            outcome='The local gate failed. Full intervention training and further allocation or coupling search were not allowed. Zero conditional-stage GPU hours were used.'
        elif name=='finite_budget_limits':
            status='verified_with_reported_limit'
            outcome='Finite-budget results and all forms are reported. Limiting solutions and asymptotic exponents are not identified.'
        elif name=='plain_technical_english_and_layout':
            outcome='Report claims and technical language were reviewed. Sentence lengths and local links pass. No automated ASD vocabulary certification is claimed.'
        rows.append({'id':name,'requirement':requirement,'status':status,'conclusion':outcome,'current_state_audit_check':key,'evidence_sha256':{p:digest(p) for p in paths}})
    output={'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'complete':True,
            'objective_sha256':audit['objective_sha256'],'completion_audit_sha256':digest(ROOT/'completion_audit.json'),
            'report_sha256':digest(report),'requirements':rows,'unresolved_required_work':[],
            'scientific_outcomes':{'A':'Limited positive Muon spectral prediction under the fixed combined predictor. AdamW gate fails.',
                                   'B':'Predictive identity structure passes. No unique physical causal mechanism is established.',
                                   'C':'Finite-budget comparisons and four-form extrapolation are reported. All added-depth primary forms fail.',
                                   'D':'Not achieved. The fixed local optimization method failed; full training was not allowed.',
                                   'E':'Achieved for the tested optimization use and added-depth precision. All negative results remain saved.'},
            'scope':'Outcome criteria are alternatives, not a requirement to obtain a positive optimizer. Work is complete under the predeclared failed-utility stopping rule. This review does not convert scientific failures into successes.'}
    with (ROOT/'requirement_review.json').open('x') as handle:
        json.dump(output,handle,indent=2);handle.write('\n')
    print(json.dumps({'complete_scope_review':True,'requirement_groups':len(rows),'unresolved_required_work':[]}))


if __name__=='__main__':
    main()
