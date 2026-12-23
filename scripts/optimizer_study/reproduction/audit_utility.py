"""Check complete utility records, fixed selection and literal gate arithmetic."""
import datetime
import json
from pathlib import Path

import numpy as np
import torch

from depthresearch.optimizer_study.analysis_io import digest
from depthresearch.optimizer_study.utility.inputs import load_cases
from depthresearch.optimizer_study.utility.scoring import confirm, select_position


def main():
    torch.set_num_threads(2)
    root = Path('results/optimizer_study')
    config = Path('configs/optimizer_study/utility')
    sources = {}
    for path in (config / 'pilot_freeze.json', config / 'confirmation_freeze.json',
                 root / 'utility_selection_freeze.json', config / 'runtime_amendment.json',
                 config / 'state_reference_amendment.json'):
        freeze = json.loads(path.read_text())
        for name, expected in freeze['sha256'].items():
            assert digest(name) == expected, name
        sources[str(path)] = digest(path)
    selection = json.loads((root / 'utility_selection.json').read_text())
    final = json.loads((root / 'utility_final.json').read_text())
    development, _ = load_cases(root / 'utility_development_manifest.json', 'development')
    cases, hashes = load_cases(root / 'utility_confirmation_manifest.json', 'confirmation')
    repeated_selection = select_position(development)
    for key, value in repeated_selection.items():
        assert selection[key] == json.loads(json.dumps(value)), key
    repeated = confirm(cases, selection)
    for key, value in repeated.items():
        assert final[key] == value, key
    selected_at = datetime.datetime.fromisoformat(json.loads((root / 'utility_selection_freeze.json').read_text())['utc'])
    amendment_sha = digest(config / 'state_reference_amendment.json')
    literal_gains, literal_rates, failures = {}, {}, []
    for case in cases:
        folder = root / f'utility_confirmation_d24_s{case["seed"]}_t{case["step"]}'
        raw = json.loads((folder / 'measurements/result.json').read_text())
        assert raw['implementation_amendment_sha256'] == amendment_sha
        manifest = json.loads((folder / 'manifest.json').read_text())
        assert selected_at < datetime.datetime.fromisoformat(manifest['utc'])
        assert '-m' in manifest['command'] and 'scripts.optimizer_study.runtime.utility_case' in manifest['command']
        by_method = {}
        for method, branch in case['methods'].items():
            points = {p['step']: p for p in branch['points']}
            start = {r['document_sha256']: r['nll'] for r in points[0]['articles']}
            end = {r['document_sha256']: r['nll'] for r in points[64]['articles']}
            gains = [start[d] - end[d] for d in start]
            by_method[method] = float(np.mean(gains)) / points[64]['gpu_seconds']
            if method == 'candidate':
                key = f'{case["step"]}:{case["seed"]}'
                literal_gains[key] = float(np.mean(gains))
                assert literal_gains[key] == final['candidate_nll_gain_per_seed'][key]
                if literal_gains[key] <= 0:
                    failures.append(f'candidate_gain:{key}')
        for baseline in ('native_muon', 'controls', f'position:{float(selection["position_exponent"])}'):
            key = f'{case["step"]}:{baseline}'
            literal_rates.setdefault(key, []).append(by_method['candidate'] - by_method[baseline])
    for key, values in literal_rates.items():
        assert np.isclose(np.mean(values), final['gain_per_gpu_second_comparisons'][key]['mean'], atol=1e-14, rtol=1e-12)
        if final['gain_per_gpu_second_comparisons'][key]['lower'] <= 0:
            failures.append(f'gain_rate_lower:{key}')
    for step in ('20480', '28672'):
        matched = final['matched_time'][step]
        if not matched['pass']:
            failures.append(f'matched_time:{step}')
        if 'comparisons' in matched:
            assert matched['pass'] == all(v['lower'] > 0 for v in matched['comparisons'].values())
    literal_pass = not failures
    assert final['pass'] is literal_pass and final['full_training_allowed'] is literal_pass
    gate = json.loads((root / 'conditional_gate.json').read_text())
    assert gate['pass'] is literal_pass and gate['utility_final_sha256'] == digest(root / 'utility_final.json')
    for name in ('utility_pilot_d8_s22_t20480', 'utility_pilot_d8_s22_t20480_module1'):
        folder = root / name
        assert json.loads((folder / 'exit.json').read_text())['returncode'] == 1
        assert not (folder / 'measurements/result.json').exists()
    output = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'passed_audit': True,
              'scientific_gate_pass': literal_pass, 'confirmation_cases': len(cases), 'development_cases': len(development),
              'article_count_per_case': 21, 'branches_per_confirmation_case': 5,
              'literal_candidate_gains': literal_gains, 'failed_gate_conditions': failures,
              'source_freeze_sha256': sources, 'confirmation_input_sha256': hashes,
              'utility_final_sha256': digest(root / 'utility_final.json'), 'script_sha256': digest(__file__),
              'scope': 'Reload complete saved branch states and check finite values, step counts, paired tokens, article hashes, update norms and full costs through the frozen input audit. Reproduce selection and all bootstrap outputs with frozen functions. Independently check gain means, rate means and gate conjunction. Preserve failed pilots and verify selection precedes confirmation. This is not an independent statistical method or a training replay.'}
    with (root / 'utility_final_audit.json').open('x') as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps({'passed_audit': True, 'scientific_gate_pass': literal_pass, 'failed_conditions': failures}))


if __name__ == '__main__':
    main()
