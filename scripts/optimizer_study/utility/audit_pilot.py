"""Audit the calibration-only pilot and project the bounded later cost."""
import argparse
import datetime
import json
from pathlib import Path

from depthresearch.optimizer_study.analysis_io import digest
from depthresearch.optimizer_study.utility.inputs import load_cases


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    args = parser.parse_args()
    root = Path('results/optimizer_study')
    plan_path = Path('configs/optimizer_study/utility/execution.json')
    plan = json.loads(plan_path.read_text())
    cases, hashes = load_cases(args.manifest, 'pilot')
    case = cases[0]
    peak = max([case['allocation']['peak_allocated_gpu_bytes']] +
               [b['peak_allocated_gpu_bytes'] for b in case['methods'].values()])
    components = case['allocation']['components_seconds']
    projections = []
    for phase in ('development', 'confirmation'):
        for job in plan[phase]:
            ratio = job['depth'] / 8
            articles = 8 if phase == 'development' else len(json.loads(Path('configs/optimizer_study/utility/documents.json').read_text())['confirmation_test'])
            adaptation = 8 if phase == 'development' else 16
            methods = list(case['methods']) if phase == 'development' else ['candidate', 'controls', 'native_muon', 'native_adamw', 'position:0.0']
            seconds = 0.
            for method in methods:
                branch = case['methods'][method]
                final = branch['points'][-1]
                train = final['train_seconds'] / 2 * 64 * ratio
                evaluation = final['evaluation_seconds'] * (articles / 2) * (3 / 2) * ratio
                storage_checks = max(0., final['gpu_seconds'] - case['added_overhead_seconds_per_branch'] - branch['loading_seconds'] -
                                     branch['preparation_seconds'] - final['train_seconds'] - final['evaluation_seconds']) * ratio
                preparation = 0.
                if method == 'candidate':
                    preparation = (components['controls'] + components['readout_and_candidate_prediction'] * adaptation / 2) * ratio
                elif method == 'controls':
                    preparation = (components['controls'] + components['controls_prediction']) * ratio
                seconds += train + evaluation + storage_checks + preparation + branch['loading_seconds'] * ratio
            # Include full shared setup and a50% margin. This is a cost estimate, not a loss estimate.
            seconds = 1.5 * (seconds + case['added_overhead_seconds_per_branch'])
            projections.append({'name': job['name'], 'expected_seconds_with_margin': seconds,
                                'hard_seconds': job['limit_seconds'], 'within_hard_limit': seconds < job['limit_seconds']})
    estimate = sum(p['expected_seconds_with_margin'] for p in projections) / 3600
    projected_peak = peak * 3
    cost_pass = all(p['within_hard_limit'] for p in projections) and estimate <= 4
    numerical_pass = peak <= plan['pilot_memory_limit_bytes'] and projected_peak <= plan['memory_limit_bytes']
    result = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'passed': numerical_pass,
              'cost_projection_pass': cost_pass, 'input_sha256': hashes,
              'execution_plan_sha256': digest(plan_path), 'manifest_sha256': digest(args.manifest),
              'measured_peak_allocated_gpu_bytes': peak, 'projected_depth24_peak_bytes': projected_peak,
              'expected_development_and_confirmation_gpu_hours': estimate, 'projections': projections,
              'limits': 'A two-step calibration pilot checks states, tokens, memory and cost only. No allocation or exponent is selected from its loss. Cost projections are uncertain; hard job and ledger limits remain active.',
              'next': 'Freeze the full utility phase before launch.' if numerical_pass and cost_pass else
                      'Stop for a preserved cost or numerical review. Do not launch the later queue.'}
    with (root / 'utility_pilot_audit.json').open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps(result), flush=True)
    if not numerical_pass or not cost_pass:
        raise RuntimeError('The utility pilot does not permit the later queue.')


if __name__ == '__main__':
    main()
