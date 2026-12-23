"""Export fixed-budget optimizer contrasts and all original depth forms."""
import csv
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from depthresearch.optimizer_study.analysis_io import digest


def csv_file(path, rows):
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    with path.open('x') as handle:
        handle.write(text.getvalue())


def main():
    root = Path('results/optimizer_study')
    source = root / 'scaling_analysis.json'
    q = json.loads(source.read_text())
    for path, expected in q['input_sha256'].items():
        assert digest(path) == expected, path
    pairs, forms, crossings = [], [], []
    for axis, group in q['axes'].items():
        for point in group.get('points', []):
            for depth, interval in point['paired_muon_minus_adamw'].items():
                pairs.append({'axis': axis, 'budget': point['budget'], 'depth': int(depth),
                              'mean_muon_minus_adamw_nll': interval['mean'], 'lower': interval['lower'],
                              'upper': interval['upper'],
                              **{f'seed{seed}': value for seed,value in zip((11,22,33), interval['per_seed'])}})
            for family, entries in point['forms'].items():
                for form, values in entries.items():
                    forms.append({'axis': axis, 'budget': point['budget'], 'family': family, 'form': form,
                                  **{f'predicted_nll_depth{d}': v for d,v in zip((8,16,24,32),values['predictions'])},
                                  **{f'fit_residual_depth{d}': v for d,v in zip((8,16,24),values['residuals'])}})
    for identity, axes in q['loss_crossings'].items():
        family, depth, seed = identity.split(':')
        for axis, targets in axes.items():
            for target, values in targets.items():
                crossings.append({'family': family, 'depth': int(depth), 'seed': int(seed),
                                  'axis': axis, 'target_nll': float(target), **values})
    out = root / 'tables/scaling'
    out.mkdir(parents=True, exist_ok=True)
    csv_file(out / 'paired_optimizer_nll.csv', pairs)
    csv_file(out / 'all_depth_forms.csv', forms)
    csv_file(out / 'all_loss_targets.csv', crossings)
    fig, axes = plt.subplots(2,2,figsize=(12,8),constrained_layout=True)
    labels = {'tokens':'Training tokens', 'training_flops':'Training FLOPs',
              'total_flops':'Training and evaluation FLOPs', 'gpu_seconds':'GPU hours'}
    colors = {8:'#2166ac',16:'#d6604d',24:'#1b7837'}
    for ax, axis in zip(axes.flat, labels):
        for depth,color in colors.items():
            rows = [r for r in pairs if r['axis']==axis and r['depth']==depth]
            scale = 3600 if axis=='gpu_seconds' else 1
            x = np.array([r['budget']/scale for r in rows])
            ax.plot(x,[r['mean_muon_minus_adamw_nll'] for r in rows],color=color,label=f'Depth {depth}')
            ax.fill_between(x,[r['lower'] for r in rows],[r['upper'] for r in rows],color=color,alpha=.15)
        ax.axhline(0,color='black',linewidth=.8)
        ax.set_xscale('log')
        ax.set_xlabel(labels[axis])
        ax.set_ylabel('Muon NLL minus AdamW NLL')
        ax.grid(alpha=.2)
    axes[0,0].legend()
    fig.suptitle('Matched-budget loss differences in the original 18 runs\nShade: paired 95% seed bootstrap interval, conditional on fixed validation windows',fontsize=12)
    plots = root / 'figures/scaling'
    plots.mkdir(parents=True,exist_ok=True)
    assert not (plots/'paired_nll.png').exists()
    for suffix in ('png','pdf','svg'):
        fig.savefig(plots/f'paired_nll.{suffix}',dpi=180)
    plt.close(fig)
    manifest = {'source_sha256':digest(source),'script_sha256':digest(__file__),
                'tables':{str(p):digest(p) for p in sorted(out.glob('*.csv'))},
                'plots':{str(p):digest(p) for p in sorted(plots.glob('paired_nll.*'))},
                'counts':{'paired_points':len(pairs),'all_form_rows':len(forms),'loss_targets':len(crossings)},
                'limits':'All original forms and loss targets are retained. Positive NLL difference favors AdamW at the specified budget. Three seeds limit uncertainty estimates. Repeated budget points are dependent. Research and development overhead is separate from these native-training frontiers. No depth32 confirmation result is loaded.'}
    with (out/'manifest.json').open('x') as handle:
        json.dump(manifest,handle,indent=2)
        handle.write('\n')
    print(json.dumps({'saved':str(out),'figure':str(plots/'paired_nll.pdf'),**manifest['counts']}))


if __name__=='__main__':
    main()
