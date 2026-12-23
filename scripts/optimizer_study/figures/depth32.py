"""Plot all frozen depth32 residuals after complete confirmation."""
from pathlib import Path
import csv
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    root = Path('results/optimizer_study')
    source = root / 'depth32_scaling_confirmation.json'
    data = json.loads(source.read_text())
    completion = json.loads((root / 'depth32_confirmation_complete.json').read_text())
    assert completion['passed'] and completion['runs'] == 6 and completion['checkpoint_count'] == 48
    assert data['original_scaling_sha256'] == sha(root / 'scaling_analysis.json')
    assert data['protocol_sha256'] == sha('configs/optimizer_study/depth32/confirmation_protocol.json')
    assert data['analysis_freeze_sha256'] == sha('configs/optimizer_study/depth32/analysis_freeze.json')
    forms = ['constant', 'inverse_depth', 'inverse_square_depth', 'log_depth']
    labels = ['Constant', '1/L', '1/L²', 'log L']
    seeds = ['11', '22', '33']
    rows = []
    for family in ('adamw', 'muon'):
        assert set(data['primary_final_tokens'][family]) == set(forms)
        for form in forms:
            item = data['primary_final_tokens'][family][form]
            assert set(item['observed_nll_per_seed']) == set(seeds)
            errors = []
            for seed in seeds:
                observed = item['observed_nll_per_seed'][seed]
                error = item['prediction'] - observed
                assert np.isfinite([observed, item['prediction'], error]).all()
                assert abs(error) == item['absolute_errors_per_seed'][seed]
                errors.append(error)
                rows.append({'family': family, 'form': form, 'seed': seed,
                             'prediction': item['prediction'], 'observed_nll': observed,
                             'signed_error': error, 'absolute_error': abs(error),
                             'frozen_form_pass': item['all_three_absolute_errors_at_most_0_01']})
            assert all(abs(v) <= .01 for v in errors) == item['all_three_absolute_errors_at_most_0_01']
    folder = root / 'figures/depth32'
    folder.mkdir(exist_ok=False)
    with (folder / 'all_seed_residuals.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), sharey=True)
    colors = ['#1261a0', '#218452', '#b56a00']
    for ax, family in zip(axes, ('adamw', 'muon')):
        ax.axhspan(-.01, .01, color='#d9ece9', zorder=0)
        for line in (-.01, 0, .01):
            ax.axhline(line, color='0.5', lw=.8, ls='--')
        for j, seed in enumerate(seeds):
            values = [next(v['signed_error'] for v in rows if v['family'] == family and v['form'] == form and v['seed'] == seed) for form in forms]
            ax.scatter(np.arange(4) + (j-1)*.16, values, s=32, color=colors[j], label=f'Seed {seed}', zorder=3)
        for index, form in enumerate(forms):
            passed = data['primary_final_tokens'][family][form]['all_three_absolute_errors_at_most_0_01']
            ax.text(index, .97, 'PASS' if passed else 'FAIL', transform=ax.get_xaxis_transform(), ha='center', va='top', fontsize=9)
        ax.set_title(family.upper())
        ax.set_xticks(range(4), labels)
        ax.set_xlim(-.5, 3.5)
        ax.grid(axis='y', alpha=.2)
        ax.set_xlabel('All four frozen forms')
    bound = max(.02, max(abs(v['signed_error']) for v in rows)*1.2)
    axes[0].set_ylim(-bound, bound)
    axes[0].set_ylabel('Predicted minus observed validation NLL')
    axes[0].legend(fontsize=9, loc='lower left')
    fig.suptitle('Depth 32 confirmation at 268435456 training tokens')
    fig.text(.5, .025, 'Each point is one training seed. The shaded band is the fixed ±0.01 criterion. No confidence intervals or form selection.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .07, 1, .94))
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(folder / f'confirmation.{extension}', dpi=180)
    plt.close(fig)
    manifest = {'source_sha256': sha(source), 'script_sha256': sha(__file__), 'rows': rows,
                'scope': 'All eight frozen form verdicts and all 24 seed residuals. No refit or selection. Four finite depths do not identify an asymptotic exponent.'}
    (folder / 'plot_data.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(json.dumps({'seed_residuals': len(rows), 'form_verdicts': 8, 'saved': str(folder)}))


if __name__ == '__main__':
    main()
