"""Descriptive depth comparisons. This is not a scaling-law identification test."""
import argparse
import json
from pathlib import Path
import numpy as np
from depthresearch.costs import training_cost

p = argparse.ArgumentParser()
p.add_argument('--out', default='results/depth_comparison.json')
a = p.parse_args()
plan = json.loads(Path('configs/main_training.json').read_text())
curves = []
for depth in plan['depths']:
    for seed in plan['seeds']:
        run = Path(f'results/h1_train_d{depth}_s{seed}')
        if not (run/'exit.json').exists() or json.loads((run/'exit.json').read_text())['returncode'] != 0:
            raise RuntimeError(f'Run has not finished successfully: {run}')
        metrics = [json.loads(line) for line in (run/'model/metrics.jsonl').read_text().splitlines()]
        if metrics[-1]['nominal_tokens'] != plan['tokens_per_run']:
            raise ValueError('Training token budgets differ.')
        cfg = {k: plan[k] for k in ('width', 'heads', 'context', 'vocab')}
        cfg.update(layers=depth, batch=plan['batch_per_gpu'])
        parameters = metrics[-1]['parameter_count']
        costs = [training_cost(cfg, parameters, m['step'], 4, 0)['total_estimated'] for m in metrics]
        if not np.all(np.diff(costs) > 0):
            raise ValueError('Compute records must increase strictly.')
        curves.append({'depth': depth, 'seed': seed, 'costs': costs,
                       'nll': [m['val_nll'] for m in metrics], 'steps': [m['step'] for m in metrics]})
common = min(c['costs'][-1] for c in curves)
if any(c['costs'][0] > common for c in curves):
    raise ValueError('No shared compute range.')
rows = []
for c in curves:
    k = int(np.searchsorted(c['costs'], common))
    k = min(max(k, 1), len(c['costs'])-1)
    rows.append({'depth': c['depth'], 'seed': c['seed'], 'matched_tokens_nll': c['nll'][-1],
                 'matched_compute_nll': float(np.interp(common, c['costs'], c['nll'])),
                 'interpolation_steps': [c['steps'][k-1], c['steps'][k]]})
fits = {}
x = np.array(plan['depths'], dtype=float)
for comparison in ('matched_tokens_nll', 'matched_compute_nll'):
    y = np.array([np.mean([r[comparison] for r in rows if r['depth'] == depth]) for depth in x])
    predictors = {'constant': np.ones((len(x), 1)),
                  'inverse_depth': np.column_stack([np.ones(len(x)), 1/x]),
                  'inverse_squared_depth': np.column_stack([np.ones(len(x)), 1/x**2]),
                  'log_depth': np.column_stack([np.ones(len(x)), np.log(x)])}
    fits[comparison] = {}
    for name, design in predictors.items():
        beta = np.linalg.lstsq(design, y, rcond=None)[0]
        residual = y-design @ beta
        fits[comparison][name] = {'coefficients': beta.tolist(), 'residuals': residual.tolist(), 'mean_squared_residual': float(np.mean(residual**2))}
result = {'matched_training_tokens': plan['tokens_per_run'], 'matched_estimated_training_flops': common,
          'rows': rows, 'descriptive_fits': fits, 'plan': 'configs/depth_report.json',
          'limits': ['Only three depth means, so residual differences do not identify an exponent.',
                     'Partially trained models on one natural-text corpus.', 'Compute-matched NLL uses interpolation.',
                     'Validation NLL uses the same sampled windows but is not the whole-corpus loss.',
                     'This report is separate from the frozen H1 predictive gate.']}
Path(a.out).write_text(json.dumps(result, indent=2))
print(a.out)
