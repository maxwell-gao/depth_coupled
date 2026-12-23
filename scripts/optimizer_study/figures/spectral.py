"""Plot every frozen primary comparison and its confirmation interval."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from depthresearch.optimizer_study.analysis_io import digest


def main():
    root = Path('results/optimizer_study')
    path = root / 'summaries/spectral.json'
    summary = json.loads(path.read_text())
    controls = ('constant', 'depth', 'position', 'gradient', 'update', 'weight', 'sharpness', 'controls', 'shuffled')
    columns = ('16384:None', '16384:24', '32768:None', '32768:24')
    labels = ('16k\nAll depths', '16k\nDepth24', '32k\nAll depths', '32k\nDepth24')
    panels = ('natural_native:adamw', 'natural_native:muon', 'normalized_common:adamw', 'normalized_common:muon')
    data = {}
    for panel in panels:
        gate = summary['gates']['h1'][panel]
        cells = [[gate['comparisons'][f'{c}:{b}'] for c in columns] for b in controls]
        data[panel] = {'means': [[v['mean_improvement'] for v in row] for row in cells],
                       'lower': [[v['lower'] for v in row] for row in cells],
                       'upper': [[v['upper'] for v in row] for row in cells], 'pass': gate['pass']}
    limit = max(abs(float(v)) for panel in data.values() for row in panel['means'] for v in row)
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), constrained_layout=True)
    for ax, panel in zip(axes.flat, panels):
        values = data[panel]
        plotted = ax.imshow(values['means'], cmap='RdBu', vmin=-limit, vmax=limit, aspect='auto')
        for i in range(len(controls)):
            for j in range(len(columns)):
                if values['lower'][i][j] > 0:
                    ax.plot(j, i, 'o', markerfacecolor='none', markeredgecolor='black', markersize=10)
        ax.set_yticks(range(len(controls)), controls)
        ax.set_xticks(range(len(columns)), labels)
        target, family = panel.split(':')
        title = 'Natural update / native Fisher' if target == 'natural_native' else 'Normalized direction / common Fisher'
        ax.set_title(f'{family.upper()} | {title}\nFull H1 gate: {"PASS" if values["pass"] else "FAIL"}', fontsize=10)
    fig.colorbar(plotted, ax=axes, label='Control primary error minus selected predictor error')
    fig.suptitle('Frozen final spectral comparisons\nCircle: paired clustered95% interval is above zero', fontsize=13)
    out = root / 'figures/spectral'
    out.mkdir(parents=True, exist_ok=True)
    assert not (out / 'comparisons.png').exists()
    for suffix in ('png', 'pdf', 'svg'):
        fig.savefig(out / f'comparisons.{suffix}', dpi=180)
    with (out / 'plot_data.json').open('x') as handle:
        json.dump({'source_sha256': digest(path), 'script_sha256': digest(__file__),
                   'panels': data, 'controls': controls, 'columns': columns,
                   'limits': 'All36 primary control comparisons per panel are shown. No new model selection. Positive mean without a circle does not pass the comparison.'}, handle, indent=2)
        handle.write('\n')
    plt.close(fig)
    print(str(out / 'comparisons.pdf'))


if __name__ == '__main__':
    main()
