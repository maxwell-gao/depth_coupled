"""Summarize every final direction condition without a new gate."""
from pathlib import Path
from datetime import datetime, timezone
from collections import defaultdict
import csv
import hashlib
import json
import numpy as np

r = Path('results/optimizer_study')
source = r / 'direction_description.json'
raw = source.read_bytes()
data = json.loads(raw)
audit = json.loads((r / 'spectral_final_audit.json').read_text())
assert audit['passed'] and data['frozen_final_test_sha256'] == audit['final_score_sha256']
protocol = Path('configs/optimizer_study/direction_description.json')
assert hashlib.sha256(protocol.read_bytes()).hexdigest() == data['description_protocol_sha256']
groups = defaultdict(list)
for row in data['rows']:
    if row['role'] != 'final':
        continue
    assert row['step'] in (16384, 32768)
    for cell, values in row['cells'].items():
        key = (row['metric'], row['magnitude'], row['depth'], row['step'], cell)
        groups[key].append((row, values))
assert len(groups) == 288
metrics = ['effective_rank', 'leading_share', 'relative_eigengap', 'off_diagonal_frobenius_share', 'block_trace', 'group0_trace_share']
output, csv_rows = [], []
for key, members in sorted(groups.items()):
    assert len(members) == 96
    assert len({(v['seed'], v['document_sha256'], v['direction_seed']) for v, _ in members}) == 96
    record = dict(zip(('metric', 'magnitude', 'depth', 'step', 'cell'), key))
    record['observations'] = 96
    record['statistics'] = {}
    for name in metrics:
        seeds = {str(seed): float(np.mean([v['spectrum'][name] for row, v in members if row['seed'] == seed])) for seed in (11, 22, 33)}
        assert np.isfinite(list(seeds.values())).all()
        record['statistics'][name] = {'mean': float(np.mean(list(seeds.values()))), 'per_seed': seeds,
                                     'seed_minimum': min(seeds.values()), 'seed_maximum': max(seeds.values())}
        csv_rows.append({k: record[k] for k in ('metric', 'magnitude', 'depth', 'step', 'cell', 'observations')} |
                        {'quantity': name, **{k: v for k, v in record['statistics'][name].items() if k != 'per_seed'},
                         **{f'seed_{k}': v for k, v in seeds.items()}})
    output.append(record)
folder = r / 'tables/directions'
folder.mkdir(exist_ok=False)
with (folder / 'all_conditions.csv').open('w') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(csv_rows[0]));writer.writeheader();writer.writerows(csv_rows)
result = {'utc': datetime.now(timezone.utc).isoformat(), 'rows': output,
          'source_sha256': hashlib.sha256(raw).hexdigest(), 'score_sha256': audit['final_score_sha256'],
          'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          'scope': 'All final checkpoint direction conditions. Each stratum has 96 repeated observations and three seed means. Seed ranges are not confidence intervals. Off-diagonal Frobenius share is not a causal computation measure. Natural gradient uses unit learning rate. Natural random uses saved raw magnitude. Only native optimizer directions are actual candidate optimizer updates. No new gate or predictor selection.'}
(folder / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({'strata': len(output), 'metric_rows': len(csv_rows)}))
