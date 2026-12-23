"""Show every fixed local utility comparison and candidate seed gain."""
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from depthresearch.optimizer_study.analysis_io import digest


def main():
    root = Path('results/optimizer_study')
    final_path = root / 'utility_final.json'
    data = json.loads(final_path.read_text())
    audit_path = root / 'utility_final_audit.json'
    audit = json.loads(audit_path.read_text())
    assert audit['passed_audit'] and audit['utility_final_sha256'] == digest(final_path)
    out = root / 'figures/utility'
    out.mkdir(exist_ok=False)
    rows = []
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    for ax, kind, mapping, scale, xlabel in [
        (axes[0], 'gain_rate', data['gain_per_gpu_second_comparisons'], 1000., 'Candidate minus control gain per GPU second ×1000'),
        (axes[2], 'matched_time', {f'{s}:{m}': v for s, r in data['matched_time'].items() for m, v in r.get('comparisons', {}).items()}, 1., 'Control minus candidate NLL at common time')]:
        labels = []
        for i, (key, value) in enumerate(mapping.items()):
            step, method = key.split(':', 1)
            labels.append(f'{int(step):,} / {method.replace("native_", "")}')
            color = '#146b52' if value['lower'] > 0 else '#9d3b31'
            ax.errorbar(value['mean'] * scale, i, xerr=np.array([[value['mean']-value['lower']], [value['upper']-value['mean']]])*scale,
                        fmt='o', color=color, capsize=3)
            rows.append({'kind': kind, 'source_step': step, 'control': method,
                         'mean': value['mean'], 'lower': value['lower'], 'upper': value['upper']})
        ax.set_yticks(range(len(labels)), labels)
        ax.invert_yaxis()
        ax.axvline(0, color='0.4', lw=1)
        ax.grid(axis='x', alpha=.2)
        ax.set_xlabel(xlabel, fontsize=9)
    for i, step in enumerate((20480, 28672)):
        for j, seed in enumerate((11, 22, 33)):
            value = data['candidate_nll_gain_per_seed'][f'{step}:{seed}']
            axes[1].scatter(i+(j-1)*.14, value, color=plt.get_cmap('tab10')(j), label=f'Seed {seed}' if i == 0 else None)
            rows.append({'kind': 'candidate_gain', 'source_step': step, 'control': f'seed:{seed}',
                         'mean': value, 'lower': '', 'upper': ''})
    axes[1].axhline(0, color='0.4', lw=1)
    axes[1].set_xticks([0, 1], ['20,480', '28,672'])
    axes[1].set_ylabel('Initial minus final candidate NLL')
    axes[1].set_xlabel('Source checkpoint')
    axes[1].legend(fontsize=9)
    axes[1].grid(axis='y', alpha=.2)
    for ax, title in zip(axes, ['All six gain-rate comparisons', 'All six candidate seed gains', 'All four matched-time comparisons']):
        ax.set_title(title, fontsize=11)
    fig.suptitle('Independent local utility gate: FAIL' if not data['pass'] else 'Independent local utility gate: PASS')
    fig.text(.5, .02, 'Intervals: fixed paired seed and article bootstrap, 2000 draws. Positive values favor the candidate. All required conditions must pass.', ha='center', fontsize=9)
    fig.tight_layout(rect=(0, .06, 1, .94))
    for extension in ('png', 'pdf', 'svg'):
        fig.savefig(out / f'confirmation.{extension}', dpi=180)
    plt.close(fig)
    with (out / 'comparisons.csv').open('w') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    result = {'source_sha256': digest(final_path), 'audit_sha256': digest(audit_path),
              'script_sha256': digest(__file__), 'rows': rows, 'gate_pass': data['pass'],
              'scope': 'All required gate comparisons and all candidate seed gains. No allocation search or new gate.'}
    (out / 'plot_data.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'saved': str(out), 'rows': len(rows)}))


if __name__ == '__main__':
    main()
