"""Report completed measured job costs and explicitly estimated arithmetic."""
import argparse
import json
from pathlib import Path
import torch
from depthresearch.costs import training_cost, probe_cost

p = argparse.ArgumentParser()
p.add_argument('--out', default='results/cost_report.json')
a = p.parse_args()
ledger = [json.loads(line) for line in Path('results/gpu_ledger.jsonl').read_text().splitlines()]
completed = {r['name']: r for r in ledger if r['event'] == 'end'}
rows = []
for name, end in completed.items():
    run = Path('results')/name
    row = dict(end)
    row['estimated_flops'] = None
    if (run/'model/last.pt').exists() and end.get('returncode') == 0:
        ck = torch.load(run/'model/last.pt', map_location='cpu', weights_only=False)
        metrics = [json.loads(s) for s in (run/'model/metrics.jsonl').read_text().splitlines()]
        m = metrics[-1]
        # The tied embedding appears twice in a state_dict. Count it once.
        parameters = sum(v.numel() for k, v in ck['model'].items() if k != 'head.weight')
        manifest = json.loads((run/'manifest.json').read_text())
        row['estimated_flops'] = training_cost(ck['config'], parameters, ck['step'], manifest['gpus'], m.get('eval_tokens', len(metrics)*8*ck['config']['batch']*ck['config']['context']*manifest['gpus']))
        row['training_tokens'] = m['nominal_tokens']
        row['val_nll'] = m['val_nll']
        row['rank0_peak_allocated_gpu_bytes'] = m['peak_gpu_bytes']
    elif (run/'probe.json').exists():
        q = json.loads((run/'probe.json').read_text())
        row['estimated_flops'] = q.get('estimated_flops')
        if row['estimated_flops'] is None:
            ck = torch.load(q['checkpoint'], map_location='cpu', weights_only=False)
            parameters = sum(v.numel() for k, v in ck['model'].items() if k != 'head.weight')
            # Early smoke probes had no sharpness or weight-spectrum controls.
            cost = probe_cost(q['model_config'], parameters, q['arguments']['batch'], q['arguments']['batches'], len(q['arguments']['scales']))
            if 'weight_spectra' not in q['directions']:
                cost['total_estimated'] -= cost.pop('weight_spectra_approximation')+cost.pop('sharpness_control')
            row['estimated_flops'] = cost
        row['peak_allocated_gpu_bytes'] = q['peak_gpu_bytes']
    rows.append(row)
active = [r for r in ledger if r['event'] == 'start' and r['name'] not in completed]
result = {'completed_gpu_hours': sum(r['gpu_hours'] for r in rows), 'unfinished_reservations': active,
          'estimated_completed_flops_where_available': sum(r['estimated_flops']['total_estimated'] for r in rows if r['estimated_flops'] is not None),
          'jobs': rows, 'method': 'docs/COMPUTE.md',
          'limits': 'Unfinished jobs are not included in completed totals. Failed jobs remain charged even when no FLOP estimate is available. Setup allowance is conservative. All arithmetic counts are estimates.'}
Path(a.out).write_text(json.dumps(result, indent=2))
print(json.dumps({k: v for k, v in result.items() if k not in ('jobs', 'limits')}))
