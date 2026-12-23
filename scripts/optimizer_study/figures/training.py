"""Plot saved training curves without fitting a new prediction model."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from depthresearch.optimizer_study.analysis_io import digest


def main():
    source = Path('results/optimizer_study/scaling_analysis.json')
    data = json.loads(source.read_text())
    out = Path('results/optimizer_study/figures/training')
    out.mkdir(parents=True, exist_ok=False)
    axes = [('tokens', 'Training tokens'), ('training_flops', 'Estimated training FLOPs'),
            ('total_flops', 'Estimated training and evaluation FLOPs'),
            ('gpu_seconds', 'Measured GPU hours per run')]
    colors = {8: '#0072B2', 16: '#D55E00', 24: '#009E73'}
    fig, panels = plt.subplots(2, 2, figsize=(11, 7), sharey=True, layout='constrained')
    plotted = []
    for panel, (axis, label) in zip(panels.flat, axes):
        for depth in (8, 16, 24):
            for family in ('adamw', 'muon'):
                runs = [[row for row in data['trajectories'][f'{family}:{depth}:{seed}']
                         if row['step'] >= 1024] for seed in (11, 22, 33)]
                lower = max(rows[0][axis] for rows in runs)
                upper = min(rows[-1][axis] for rows in runs)
                budget = np.geomspace(lower, upper, 200)
                values = np.stack([np.interp(budget, [row[axis] for row in rows],
                                             [row['nll'] for row in rows]) for rows in runs])
                assert np.isfinite(values).all() and upper > lower > 0
                x = budget / 3600 if axis == 'gpu_seconds' else budget
                panel.fill_between(x, values.min(0), values.max(0), color=colors[depth], alpha=.09)
                panel.plot(x, values.mean(0), color=colors[depth],
                           linestyle='-' if family == 'adamw' else '--', linewidth=1.7,
                           label=f'{family.upper() if family == "muon" else "AdamW"}, depth {depth}')
                plotted.append({'axis': axis, 'depth': depth, 'family': family,
                                'budget': budget.tolist(), 'mean_nll': values.mean(0).tolist(),
                                'minimum_seed_nll': values.min(0).tolist(),
                                'maximum_seed_nll': values.max(0).tolist()})
        panel.set_xscale('log')
        panel.set_xlabel(label)
        panel.set_ylabel('Validation NLL')
        panel.grid(alpha=.2)
    panels[0, 0].legend(fontsize=8, ncol=2)
    fig.suptitle('Steps 1024 to 32768. Lines: mean of three seeds. Bands: seed range.', fontsize=11)
    for suffix in ('png', 'pdf', 'svg'):
        fig.savefig(out / f'training_curves.{suffix}', dpi=180)
    plt.close(fig)
    result = {'input_sha256': digest(source), 'script_sha256': digest(__file__),
              'scope': 'Descriptive curves. Use each group only within its measured seed overlap. '
                       'Linear interpolation; no extrapolation. Bands are not confidence intervals. '
                       'GPU time includes recorded evaluation, checkpoint and wrapper overhead. '
                       'Research probes and development costs are reported in the separate research ledger.',
              'curves': plotted}
    with (out / 'plot_data.json').open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps({'saved': str(out), 'curves': len(plotted)}))


if __name__ == '__main__':
    main()
