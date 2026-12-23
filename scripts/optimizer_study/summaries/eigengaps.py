"""Describe target eigengaps without changing the spectral gates."""
from pathlib import Path
import hashlib
import json
from datetime import datetime, timezone
import numpy as np

root = Path('results/optimizer_study')
source = root / 'spectral_final.json'
raw = source.read_bytes()
audit = json.loads((root / 'spectral_final_audit.json').read_text())
assert audit['passed'] and hashlib.sha256(raw).hexdigest() == audit['final_score_sha256']
data = json.loads(raw)
rows = data['h1_rows']
results = []
for target in ('natural_native', 'normalized_common'):
    for family in ('adamw', 'muon'):
        for depth in (8, 16, 24):
            paired = {}
            checkpoints = {}
            for step in (16384, 32768):
                selected = [r for r in rows if r['target_mode'] == target and r['family'] == family and r['depth'] == depth and r['step'] == step]
                assert len(selected) == 96
                gaps = np.array([r['scores']['candidate']['target_relative_eigengap'] for r in selected])
                assert np.all(np.isfinite(gaps)) and np.all(gaps >= 0)
                checkpoints[str(step)] = {
                    'observations': len(selected),
                    'relative_gap_minimum': float(gaps.min()),
                    'relative_gap_quantiles_05_50_95': np.quantile(gaps, [.05, .5, .95]).tolist(),
                    'relative_gap_mean': float(gaps.mean()),
                    'relative_gap_maximum': float(gaps.max()),
                }
                paired[step] = {(r['seed'], r['document_sha256'], r['direction_seed']): r for r in selected}
            assert paired[16384].keys() == paired[32768].keys()
            seed_changes = {}
            for seed in (11, 22, 33):
                changes = [paired[32768][key]['scores']['candidate']['leading_mode'] - paired[16384][key]['scores']['candidate']['leading_mode']
                           for key in paired[16384] if key[0] == seed]
                assert len(changes) == 32
                seed_changes[str(seed)] = float(np.mean(changes))
            results.append({'target_mode': target, 'family': family, 'depth': depth,
                            'checkpoints': checkpoints,
                            'paired_leading_mode_error_change_per_seed': seed_changes})
result = {
    'utc': datetime.now(timezone.utc).isoformat(),
    'source_sha256': audit['final_score_sha256'],
    'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    'definition': 'Relative gap is (lambda1-lambda2)/lambda1. Error change is late minus early.',
    'results': results,
    'limits': [
        'This is a descriptive check after final scoring. It adds no test or gate.',
        'Quantiles describe repeated observations. They are not confidence bounds.',
        'A large target eigengap separates its leading eigenvector from its second mode.',
        'It does not show that the leading eigenvector stays fixed across checkpoints.',
        'It does not measure the predicted eigengap or prove a cause of prediction error.',
        'The earlier studies remain separate evidence.',
    ],
}
path = root / 'summaries/eigengaps.json'
with path.open('x') as handle:
    json.dump(result, handle, indent=2)
    handle.write('\n')
for r in results:
    if r['target_mode'] == 'natural_native' and r['family'] == 'adamw' and r['depth'] == 24:
        print(json.dumps(r, indent=2))
