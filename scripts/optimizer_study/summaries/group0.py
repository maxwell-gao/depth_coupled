"""Report the saved group-zero diagonal trace share."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import csv
import numpy as np

r = Path('results/optimizer_study')
source = r / 'spectral_final.json'
raw = source.read_bytes()
audit = json.loads((r / 'spectral_final_audit.json').read_text())
assert audit['passed'] and hashlib.sha256(raw).hexdigest() == audit['final_score_sha256']
rows = json.loads(raw)['h1_rows']
output = []
for target in ('natural_native', 'normalized_common'):
    for family in ('adamw', 'muon'):
        for depth in (8, 16, 24):
            for step in (16384, 32768):
                selected = [v for v in rows if all(v[k] == x for k, x in
                            [('target_mode', target), ('family', family), ('depth', depth), ('step', step)])]
                assert len(selected) == 96
                identities = {(v['seed'], v['document_sha256'], v['direction_seed']) for v in selected}
                assert len(identities) == 96
                values = np.array([v['group0_trace_share'] for v in selected])
                assert np.isfinite(values).all() and ((values >= 0) & (values <= 1)).all()
                seeds = {str(seed): float(np.mean([v['group0_trace_share'] for v in selected if v['seed'] == seed])) for seed in (11, 22, 33)}
                output.append({'target_mode': target, 'family': family, 'depth': depth, 'step': step,
                               'observations': len(values), 'mean': float(values.mean()),
                               'seed_mean_minimum': min(seeds.values()), 'seed_mean_maximum': max(seeds.values()),
                               'observation_minimum': float(values.min()), 'observation_maximum': float(values.max()),
                               'seed_11': seeds['11'], 'seed_22': seeds['22'], 'seed_33': seeds['33']})
folder = r / 'tables/group0'
folder.mkdir(exist_ok=False)
with (folder / 'trace_shares.csv').open('w') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(output[0]));writer.writeheader();writer.writerows(output)
summary = {'utc': datetime.now(timezone.utc).isoformat(), 'source_sha256': audit['final_score_sha256'],
           'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'rows': output,
           'definition': 'G00 divided by trace(G) before removal of group zero and before block trace normalization.',
           'scope': 'Group zero contains tied embedding and output weights and final normalization. The share uses the matching target direction scaling and Fisher metric. It is a diagonal trace share, not a share of the combined update energy. Cross-group terms affect the combined update. This is a saved descriptive measurement, not a new gate. Seed ranges are not confidence intervals.'}
(folder / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print(json.dumps({'strata': len(output), 'depth24_natural': [v for v in output if v['depth'] == 24 and v['target_mode'] == 'natural_native']}))
