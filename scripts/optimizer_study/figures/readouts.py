"""Plot internal error similarity and diagonal variation without new gates."""
import collections
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from depthresearch.optimizer_study.analysis_io import digest


def main():
    root = Path('results/optimizer_study')
    source = root / 'readout_description.json'
    q = json.loads(source.read_text())
    assert q['frozen_final_test_sha256'] == digest(root / 'spectral_final.json')
    groups = collections.defaultdict(list)
    for row in q['rows']:
        groups[row['family'], row['depth'], row['step'], row['role'], row['seed']].append(row)
    metrics = ('scalar_covariance.C_over_A', 'vector_covariance.C_over_A',
               'scalar_covariance.diagonal_coefficient_of_variation',
               'vector_covariance.diagonal_coefficient_of_variation')
    plotted = []
    identities = sorted({key[:4] for key in groups})
    assert len(identities) == 36
    for family, depth, step, role in identities:
        item = {'family': family, 'depth': depth, 'step': step, 'role': role, 'statistics': {}}
        for metric in metrics:
            values = []
            for seed in (11, 22, 33):
                rows = groups[family, depth, step, role, seed]
                assert len(rows) == 16
                values.append(float(np.mean([r['stats'][metric] for r in rows])))
            item['statistics'][metric] = {'mean': float(np.mean(values)), 'min': min(values),
                                          'max': max(values), 'per_seed': dict(zip(('11','22','33'), values))}
        plotted.append(item)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    steps = (4096, 8192, 12288, 16384, 24576, 32768)
    labels = ('4096\nFit', '8192\nFit', '12288\nSelection', '16384\nFinal', '24576\nSelection', '32768\nFinal')
    colors = {8: '#2166ac', 16: '#d6604d', 24: '#1b7837'}
    titles = ('Scalar NLL error covariance: C/A', 'Probability error covariance: C/A',
              'Scalar NLL error covariance: diagonal variation',
              'Probability error covariance: diagonal variation')
    for ax, metric, title in zip(axes.flat, metrics, titles):
        for row in plotted:
            offset = ((8,16,24).index(row['depth']) - 1) * .16 + (-.035 if row['family'] == 'adamw' else .035)
            x = steps.index(row['step']) + offset
            values = row['statistics'][metric]
            ax.errorbar(x, values['mean'], yerr=[[values['mean'] - values['min']], [values['max'] - values['mean']]],
                        fmt='o' if row['family'] == 'adamw' else 'x', color=colors[row['depth']],
                        markersize=5, capsize=2, linewidth=1)
        ax.set_xticks(range(6), labels, fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel('Mean off-diagonal / mean diagonal' if metric.endswith('C_over_A') else 'Diagonal standard deviation / mean')
        ax.grid(axis='y', alpha=.2)
    legend = [Line2D([0],[0], marker='o', color='none', markeredgecolor='black', label='AdamW'),
              Line2D([0],[0], marker='x', color='none', markeredgecolor='black', label='Muon')]
    legend += [Line2D([0],[0], color=color, label=f'Depth {depth}') for depth,color in colors.items()]
    fig.legend(handles=legend, loc='outside lower center', ncol=5)
    fig.suptitle('Internal error structure at fixed training steps\nBars show the three-seed range; they are not confidence intervals', fontsize=12)
    out = root / 'figures/readouts'
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / 'structure.png').exists()
    for suffix in ('png', 'pdf', 'svg'):
        fig.savefig(out / f'structure.{suffix}', dpi=180)
    with (out / 'plot_data.json').open('x') as handle:
        json.dump({'source_sha256': digest(source), 'script_sha256': digest(__file__), 'groups': plotted,
                   'limits': 'Descriptive only. Each seed mean uses16 articles. Article groups differ between fit, selection and final roles, so no line joins checkpoints. Bars show seed ranges, not confidence intervals. C/A and diagonal variation do not establish a depth law or a computational regime change.'}, handle, indent=2, allow_nan=False)
        handle.write('\n')
    plt.close(fig)
    print(str(out / 'structure.pdf'))


if __name__ == '__main__':
    main()
