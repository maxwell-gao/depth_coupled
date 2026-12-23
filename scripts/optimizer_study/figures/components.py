"""Plot the three fixed primary error components."""
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

root = Path('results/optimizer_study')
source = root / 'summaries/spectral.json'
data = json.loads(source.read_text())
audit = json.loads((root / 'spectral_final_audit.json').read_text())
assert audit['passed'] and data['source_sha256'] == audit['final_score_sha256']
output = root / 'figures/components'
output.mkdir(exist_ok=False)
methods = [('candidate', 'Selected readout', '#1261a0'),
           ('controls', 'All controls', '#b56a00'),
           ('sharpness', 'Sharpness', '#a83055')]
metrics = [('effective_rank', 'Effective-rank error / depth'),
           ('leading_share', 'Leading eigenvalue share error'),
           ('leading_mode', '1 - squared leading-vector overlap')]
strata = [(step, depth) for step in (16384, 32768) for depth in (8, 16, 24)]
rows = []
for target in ('natural_native', 'normalized_common'):
    fig, axes = plt.subplots(2, 3, figsize=(14, 7.5), sharex=True)
    for row_index, family in enumerate(('adamw', 'muon')):
        for col, (metric, label) in enumerate(metrics):
            ax = axes[row_index, col]
            for j, (method, legend, color) in enumerate(methods):
                selected = []
                for step, depth in strata:
                    matches = [v for v in data['h1'] if all(v[k] == value for k, value in
                               [('family', family), ('target_mode', target), ('method', method), ('step', step), ('depth', depth)])]
                    assert len(matches) == 1
                    v = matches[0]
                    assert v['observations'] == 96
                    stat = v['statistics'][metric]
                    assert set(stat['per_seed']) == {'11', '22', '33'}
                    assert np.isclose(v['statistics']['primary']['mean'], np.mean([v['statistics'][m]['mean'] for m, _ in metrics]))
                    selected.append(stat)
                    rows.append({'family': family, 'target': target, 'method': method, 'step': step, 'depth': depth, 'metric': metric, **stat})
                means = np.array([v['mean'] for v in selected])
                bounds = np.array([[v['seed_min'] for v in selected], [v['seed_max'] for v in selected]])
                ax.errorbar(np.arange(6) + (j - 1)*0.19, means, yerr=[means-bounds[0], bounds[1]-means],
                            fmt='o', ms=4, capsize=2, color=color, label=legend)
            ax.axvline(2.5, color='0.7', lw=1)
            ax.set_title(f'{family.upper()}: {label}', fontsize=10)
            ax.set_xticks(range(6), ['8', '16', '24', '8', '16', '24'])
            ax.set_ylim(bottom=0)
            ax.grid(axis='y', alpha=.2)
            if row_index == 1:
                ax.set_xlabel('Depth: steps 16384 (left) and 32768 (right)')
    axes[0, 0].legend(fontsize=9)
    fig.suptitle(f'Fixed spectral error components: {target}', fontsize=14)
    fig.text(.5, .015, 'Bars: minimum and maximum of three seed means, not confidence intervals. Lower error is better. Gates remain unchanged.', ha='center', fontsize=10)
    fig.tight_layout(rect=(0, .05, 1, .95))
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(output / f'{target}.{extension}', dpi=160)
    plt.close(fig)
manifest = {'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
            'score_sha256': data['source_sha256'],
            'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'rows': rows,
            'scope': 'Descriptive component plot. No new selection, test or gate. All methods remain in the complete tables.'}
(output / 'plot_data.json').write_text(json.dumps(manifest, indent=2) + '\n')
print(json.dumps({'rows': len(rows), 'figures': 2, 'primary_mean_arithmetic': 'passed'}))
