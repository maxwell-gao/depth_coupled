"""Check fold isolation, saved fits, and fixed final gates on artificial data."""
import copy
import numpy as np
import pytest
from depthresearch.optimizer_study.selection import select, fold, fit_records, encode, decode
from depthresearch.optimizer_study.scoring import evaluate, factorial, gates


def probe(seed, role, step=4096, depth=8):
    rng = np.random.default_rng(seed + step)
    a = rng.normal(size=(depth, depth)); covariance = a @ a.T + np.eye(depth)
    readout = {'readout_covariance': covariance.tolist(), 'readout_nll': rng.uniform(1, 4, depth).tolist(),
               'vector_second_moment': (covariance * .2).tolist(), 'vector_covariance': (covariance * .1).tolist()}
    controls = {'gradient_norms': rng.uniform(.1, 1, depth + 1).tolist(),
                'update_norms': rng.uniform(.01, .1, depth + 1).tolist(),
                'weight_spectra': [{'hill_alpha': 2., 'effective_rank': 3., 'top_share': .5, 'frobenius_squared': 4.}] * (depth + 1),
                'sampled_fisher_trace_draws': [rng.uniform(.1, 1, depth + 1).tolist()] * 4}
    geometry = {}
    for m in (0, 1):
        for d in (0, 1):
            matrix = np.eye(depth + 1) + (m + 1) * .1 + np.diag(np.linspace(0, d + .2, depth + 1))
            geometry[f'{m}_native_{d}'] = {'native_metric_grams': [matrix.tolist()] * 3, 'common_metric_grams': [matrix.tolist()] * 3}
    record = {'readouts': [readout] * 2, 'direction_seed': 4991, 'document': {'sha256': f'doc-{role}'}, 'geometry': geometry}
    return {'seed': seed, 'depth': depth, 'step': step, 'role': role, 'records': [record],
            'controls': [{'4991': controls}] * 2, 'checkpoints': [{'sha256': f'{seed}-{m}'} for m in (0, 1)],
            'direction_metadata': [{'4991': {'native': {'natural_norms': [.1] * (depth + 1)}}}] * 2}


def test_fold_excludes_seed_depth_and_role():
    items = [probe(seed, role, depth=depth) for seed in (11, 22, 33) for role in ('fit', 'selection', 'final') for depth in (8, 16, 24)]
    chosen = fold(items, 'fit', 11)
    assert len(chosen) == 4
    assert all(q['seed'] != 11 and q['depth'] != 24 and q['role'] == 'fit' for q in chosen)
    with pytest.raises(ValueError, match='Final-role'):
        select([{'role': 'final'}])


def test_saved_fit_and_final_scoring_do_not_change_selection():
    items = [probe(seed, role, step) for seed in (11, 22, 33) for role, step in (('fit', 4096), ('selection', 12288))]
    selection = select(items); original = copy.deepcopy(selection)
    assert len(selection['h1']) == 12 and len(selection['h2']) == 3
    test = probe(11, 'final', 16384)
    h1, h2 = evaluate([test], selection)
    assert len(h1) == 4 and len(h2) == 1
    assert selection == original
    assert all('shuffled' in row['scores'] for row in h1)
    assert all(np.isfinite(row['scores']['candidate']['primary']) for row in h1 + h2)
    assert factorial(test['records'][0])['interaction']['relative_frobenius'] >= 0
    model = fit_records([(np.ones((4, 1)), np.eye(2))])
    assert np.allclose(model.predict(np.ones((4, 1)), 2), decode(encode(model)).predict(np.ones((4, 1)), 2))


def test_ties_fail_and_secondary_cannot_replace_primary():
    from depthresearch.optimizer_study.predict import BASELINES
    rows = []
    for seed in (11, 22, 33):
        for step in (16384, 32768):
            for family in ('adamw', 'muon'):
                for target in ('natural_native', 'normalized_common'):
                    scores = {name: {'primary': 1.} for name in BASELINES + ('shuffled', 'candidate')}
                    if target == 'normalized_common':
                        scores['candidate']['primary'] = 0.
                    rows.append({'seed': seed, 'step': step, 'family': family, 'target_mode': target,
                                 'depth': 24, 'document_sha256': 'a', 'scores': scores})
    identity_rows = [{**r, 'scores': {'base': {'primary': 1.}, 'candidate': {'primary': 1.}}}
                     for r in rows if r['family'] == 'adamw' and r['target_mode'] == 'natural_native']
    result = gates(rows, identity_rows)
    assert result['h1']['normalized_common:adamw']['pass']
    assert not result['h1']['natural_native:adamw']['pass']
    assert not result['local_utility_test_allowed']
    assert not result['full_H4_training_allowed']
