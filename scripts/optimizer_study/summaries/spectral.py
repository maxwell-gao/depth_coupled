"""Summarize all final spectral scores without selecting another predictor."""
import collections
import json
from pathlib import Path

import numpy as np

from depthresearch.optimizer_study.analysis_io import digest


def grouped(rows, keys, values):
    groups = collections.defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    output = []
    for identity, members in sorted(groups.items()):
        result = dict(zip(keys, identity))
        result['observations'] = len(members)
        result['statistics'] = {}
        for metric in values:
            seeds = sorted({r['seed'] for r in members})
            per_seed = {str(seed): float(np.mean([r[metric] for r in members if r['seed'] == seed])) for seed in seeds}
            result['statistics'][metric] = {'mean': float(np.mean(list(per_seed.values()))),
                                            'per_seed': per_seed,
                                            'seed_min': min(per_seed.values()), 'seed_max': max(per_seed.values())}
        output.append(result)
    return output


def main():
    root = Path('results/optimizer_study')
    source = root / 'spectral_final.json'
    audit = json.loads((root / 'spectral_final_audit.json').read_text())
    assert audit['passed'] and audit['final_score_sha256'] == digest(source)
    q = json.loads(source.read_text())
    h1, h2, factorial = [], [], []
    metrics = ('primary', 'effective_rank', 'leading_share', 'leading_mode',
               'matrix_relative_frobenius', 'target_relative_eigengap')
    for row in q['h1_rows']:
        identity = {k: row[k] for k in ('family', 'target_mode', 'depth', 'seed', 'step')}
        for method, scores in row['scores'].items():
            h1.append({**identity, 'method': method, **{m: scores[m] for m in metrics}})
    for row in q['h2_rows']:
        identity = {k: row[k] for k in ('depth', 'seed', 'step')}
        for method, scores in row['scores'].items():
            h2.append({**identity, 'method': method, **scores})
        for effect, scores in row['factorial'].items():
            factorial.append({**identity, 'effect': effect, 'relative_frobenius': scores['relative_frobenius']})
    summary = {'source_sha256': digest(source), 'gates': q['gates'],
               'h1': grouped(h1, ('family', 'target_mode', 'depth', 'step', 'method'), metrics),
               'h2': grouped(h2, ('depth', 'step', 'method'), metrics),
               'factorial': grouped(factorial, ('depth', 'step', 'effect'), ('relative_frobenius',)),
               'limits': 'Descriptive means keep all frozen methods and all final strata. Seed minima and maxima are not confidence intervals. Only the saved frozen clustered-bootstrap gates determine confirmation. Factorial distances are not variance shares or evidence of a computational regime transition.'}
    out = root / 'summaries'
    out.mkdir(exist_ok=True)
    with (out / 'spectral.json').open('x') as handle:
        json.dump(summary, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps({'saved': str(out / 'spectral.json'), 'h1_strata': len(summary['h1']),
                      'h2_strata': len(summary['h2']), 'factorial_strata': len(summary['factorial'])}))


if __name__ == '__main__':
    main()
