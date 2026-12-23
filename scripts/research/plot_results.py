"""Render final research figures only from completed reports."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from depthresearch.costs import training_cost

p = argparse.ArgumentParser()
p.add_argument('--out', default='results/figures')
a = p.parse_args()
# Require both complete reports; partial runs are not final figures.
depth_report = json.loads(Path('results/depth_comparison.json').read_text())
h1 = json.loads(Path('results/h1_analysis.json').read_text())
plan = json.loads(Path('configs/main_training.json').read_text())
out = Path(a.out);out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42})
fig, axes = plt.subplots(1, 3, figsize=(13, 3.8), constrained_layout=True)
for depth, color in zip((8, 16, 24), ('#0072B2', '#D55E00', '#009E73')):
    logs = []
    for seed in (11, 22, 33):
        run = Path(f'results/h1_train_d{depth}_s{seed}')
        assert json.loads((run/'exit.json').read_text())['returncode'] == 0
        rows = [json.loads(line) for line in (run/'model/metrics.jsonl').read_text().splitlines()]
        assert rows[-1]['step'] == 32768
        logs.append(rows)
    steps = [r['step'] for r in logs[0]]
    assert all([r['step'] for r in rows] == steps for rows in logs)
    values = np.array([[r['val_nll'] for r in rows] for rows in logs])
    mean, std = values.mean(0), values.std(0, ddof=1)
    tokens = np.array([r['nominal_tokens'] for r in logs[0]])/1e6
    config = {k: plan[k] for k in ('width', 'heads', 'context', 'vocab')}
    config.update(layers=depth, batch=plan['batch_per_gpu'])
    parameters = logs[0][-1]['parameter_count']
    flops = np.array([training_cost(config, parameters, r['step'], 4, r['eval_tokens'])['total_estimated'] for r in logs[0]])/1e15
    for axis, x in zip(axes[:2], (tokens, flops)):
        axis.plot(x, mean, color=color, label=f'{depth} layers')
        axis.fill_between(x, mean-std, mean+std, color=color, alpha=0.15)
    for i, rows in enumerate(logs):
        axes[2].plot([r['wall_seconds']/60 for r in rows], [r['val_nll'] for r in rows], color=color, alpha=0.6,
                     label=f'{depth} layers' if i == 0 else None)
for axis, label in zip(axes, ('Training tokens (millions)', 'Estimated training + evaluation PFLOPs', 'Logged wall time (minutes)')):
    axis.set(xlabel=label, ylabel='Validation NLL (nats/token)')
    axis.grid(alpha=0.2)
axes[0].legend(frameon=False)
fig.suptitle('Matched language-model training; bands show ±1 seed standard deviation')
for extension in ('png', 'pdf'):
    fig.savefig(out/f'training_curves.{extension}', dpi=180)
plt.close(fig)
fig, axes = plt.subplots(2, 2, figsize=(12, 7), constrained_layout=True)
for row, step in enumerate(('16384', '32768')):
    for col, scope in enumerate(('pooled', 'depth24')):
        axis = axes[row, col]
        intervals = h1['groups'][step]['paired_intervals'][scope]
        names = list(intervals)
        mean = np.array([intervals[n]['mean_improvement'] for n in names])
        low = np.array([intervals[n]['lower'] for n in names]);high = np.array([intervals[n]['upper'] for n in names])
        y = np.arange(len(names))
        axis.hlines(y, low, high, color='#0072B2')
        axis.scatter(mean, y, color='#0072B2', s=24, zorder=3)
        axis.axvline(0, color='black', linestyle='--', linewidth=1)
        axis.set(yticks=y, yticklabels=names, title=f'Step {step}; {scope}', xlabel='Baseline error − readout-augmented error')
        axis.invert_yaxis();axis.grid(axis='x', alpha=0.2)
fig.suptitle('Held-out H1 prediction: paired 95% bootstrap intervals; only three seeds')
for extension in ('png', 'pdf'):
    fig.savefig(out/f'h1_prediction_intervals.{extension}', dpi=180)
plt.close(fig)
(out/'figure_scope.json').write_text(json.dumps({
    'training_bands': 'One sample standard deviation across three model seeds. Not confidence intervals.',
    'wall_time': 'Training-log wall time includes in-loop evaluation and prior checkpoint writes. It excludes process startup and final output writes. Use the job ledger for total GPU-hours.',
    'flops': 'Estimated arithmetic, including optimizer and evaluation. See docs/COMPUTE.md.',
    'h1_intervals': 'The frozen paired seed/document bootstrap. Positive values favor the readout-augmented predictor. See report limits.'}, indent=2))
print(out)
