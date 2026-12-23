"""Export complete frozen spectral comparisons and descriptive seed means."""
import csv
import io
import json
from pathlib import Path

from depthresearch.optimizer_study.analysis_io import digest


def save(path, rows):
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    with path.open('x') as handle:
        handle.write(text.getvalue())


def means(table):
    rows = []
    for entry in table:
        row = {k: v for k, v in entry.items() if k != 'statistics'}
        for metric, values in entry['statistics'].items():
            row[metric + '_mean'] = values['mean']
            for seed, value in values['per_seed'].items():
                row[metric + '_seed' + seed] = value
        rows.append(row)
    return rows


def main():
    root = Path('results/optimizer_study')
    source = root / 'summaries/spectral.json'
    summary = json.loads(source.read_text())
    audit = json.loads((root / 'summaries/spectral_audit.json').read_text())
    assert audit['passed'] and audit['source_sha256'] == digest(source)
    out = root / 'tables'
    out.mkdir(exist_ok=True)
    rows = []
    for panel, gate in summary['gates']['h1'].items():
        target, family = panel.split(':')
        for name, comparison in gate['comparisons'].items():
            step, depth, control = name.split(':')
            rows.append({'family': family, 'target': target, 'step': int(step),
                         'depth_scope': 'all' if depth == 'None' else depth, 'control': control,
                         **comparison, 'comparison_pass': comparison['lower'] > 0,
                         'full_gate_pass': gate['pass']})
    save(out / 'h1_gate_comparisons.csv', rows)
    h2 = []
    for name, comparison in summary['gates']['h2']['comparisons'].items():
        step, depth = name.split(':')
        h2.append({'step': int(step), 'depth_scope': 'all' if depth == 'None' else depth,
                   **comparison, 'comparison_pass': comparison['lower'] > 0,
                   'full_gate_pass': summary['gates']['h2']['pass']})
    save(out / 'h2_gate_comparisons.csv', h2)
    for name in ('h1', 'h2', 'factorial'):
        save(out / f'{name}_descriptive_seed_means.csv', means(summary[name]))
    manifest = {'source_sha256': digest(source), 'script_sha256': digest(__file__),
                'files': {str(p): digest(p) for p in sorted(out.glob('*.csv'))},
                'definitions': {'h1_gate_comparisons': 'Positive improvement is control primary error minus candidate primary error. The full gate requires every declared comparison to pass.',
                                'h2_gate_comparisons': 'Positive improvement is base identity-model primary error minus selected identity-model error.',
                                'descriptive_seed_means': 'Each cell averages its paired article and direction observations within each seed. The reported mean gives equal weight to the three seeds. These tables do not define new gates.',
                                'factorial': 'Relative Frobenius distances under normalized directions and common Fisher metric. Distances are not fractions of variance.'},
                'limits': 'All frozen methods and all final strata are retained. Descriptive scalar/vector comparisons are secondary. Only the original saved gates determine confirmation.'}
    with (out / 'manifest.json').open('x') as handle:
        json.dump(manifest, handle, indent=2)
        handle.write('\n')
    print(json.dumps({'saved': str(out), 'h1_comparisons': len(rows), 'h2_comparisons': len(h2)}))


if __name__ == '__main__':
    main()
