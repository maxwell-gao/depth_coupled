"""Score frozen models and retain failed gates and paired matrix contrasts."""
import numpy as np
from depthresearch.h1 import normalize_gram, spectral_errors, paired_interval
from .predict import BASELINES, CANDIDATES, TARGETS, features, native_target, identity_features
from .selection import decode


def errors(prediction, target):
    result = spectral_errors(prediction, target)
    ep, vp = np.linalg.eigh(prediction); et, vt = np.linalg.eigh(target)
    cosine = np.clip(np.linalg.svd(vp[:, -2:].T @ vt[:, -2:], compute_uv=False), 0, 1)
    result.update({'top_two_angles_radians': np.arccos(cosine).tolist(),
                   'predicted_spectrum': ep.tolist(), 'target_spectrum': et.tolist()})
    return result


def identity_cells(record):
    return {(m, d): normalize_gram(np.asarray(record['geometry'][f'{m}_native_{d}']['common_metric_grams'][1])[1:, 1:])
            for m in (0, 1) for d in (0, 1)}


def factorial(record):
    cells = identity_cells(record)
    effects = {'model_at_adamw_direction': cells[1, 0] - cells[0, 0],
               'model_at_muon_direction': cells[1, 1] - cells[0, 1],
               'direction_at_adamw_model': cells[0, 1] - cells[0, 0],
               'direction_at_muon_model': cells[1, 1] - cells[1, 0],
               'interaction': cells[1, 1] - cells[1, 0] - cells[0, 1] + cells[0, 0]}
    scale = np.mean([np.linalg.norm(v) for v in cells.values()])
    return {name: {'matrix': value.tolist(), 'relative_frobenius': float(np.linalg.norm(value) / scale)}
            for name, value in effects.items()}


def evaluate(items, selection):
    if any(q['role'] != 'final' for q in items):
        raise ValueError('Final scoring requires final-role measurements.')
    h1, h2 = [], []
    cache = {}
    def model(state, key):
        if key not in cache:
            cache[key] = decode(state)
        return cache[key]
    for q in items:
        seed, depth, step = q['seed'], q['depth'], q['step']
        for r in q['records']:
            identity = {'seed': seed, 'depth': depth, 'step': step,
                        'document_sha256': r['document']['sha256'], 'direction_seed': r['direction_seed']}
            for target_mode in TARGETS:
                for family in (0, 1):
                    key = f'{target_mode}:{family}:{seed}'; fit = selection['h1'][key]
                    target, share = native_target(q, r, family, target_mode)
                    scores = {}
                    for method in BASELINES + CANDIDATES + (fit['selected'] + '_shuffled',):
                        shuffle = method.endswith('_shuffled'); feature_method = method.removesuffix('_shuffled')
                        predictor = model(fit['models'][method], ('h1', key, method))
                        predicted = predictor.predict(features(q, r, family, feature_method, shuffle), depth)
                        scores[method] = errors(predicted, target)
                    scores['candidate'] = scores[fit['selected']]
                    scores['shuffled'] = scores[fit['selected'] + '_shuffled']
                    h1.append({**identity, 'family': ('adamw', 'muon')[family], 'target_mode': target_mode,
                               'selected': fit['selected'], 'group0_trace_share': share, 'scores': scores})
            fit = selection['h2'][str(seed)]; cells = identity_cells(r); scores = {}; cell_scores = {}
            for kind in ('base', 'model', 'direction', 'full'):
                predictor = model(fit['models'][kind], ('h2', seed, kind)); values = []
                for (destination, source), target in cells.items():
                    prediction = predictor.predict(identity_features(depth, step, destination, source, kind), depth)
                    value = errors(prediction, target); values.append(value)
                    cell_scores[f'{kind}:{destination}:{source}'] = value
                scores[kind] = {metric: float(np.mean([v[metric] for v in values])) for metric in
                                ('primary', 'effective_rank', 'leading_share', 'leading_mode', 'matrix_relative_frobenius', 'target_relative_eigengap')}
            scores['candidate'] = scores[fit['selected']]
            h2.append({**identity, 'selected': fit['selected'], 'scores': scores,
                       'cell_scores': cell_scores, 'factorial': factorial(r)})
    return h1, h2


def gates(h1, h2):
    result = {'h1': {}, 'h2': {}, 'limits': 'Three independent seeds. Two fixed training direction batches. Article windows remain paired.'}
    for target in TARGETS:
        for family in ('adamw', 'muon'):
            cells = {}
            for step in (16384, 32768):
                rows = [r for r in h1 if r['target_mode'] == target and r['family'] == family and r['step'] == step]
                for depth in (None, 24):
                    for baseline in BASELINES + ('shuffled',):
                        cells[f'{step}:{depth}:{baseline}'] = paired_interval(rows, baseline, depth=depth)
            result['h1'][f'{target}:{family}'] = {'pass': all(v['lower'] > 0 for v in cells.values()), 'comparisons': cells}
    cells = {}
    for step in (16384, 32768):
        for depth in (None, 24):
            cells[f'{step}:{depth}'] = paired_interval([r for r in h2 if r['step'] == step], 'base', depth=depth)
    result['h2'] = {'pass': all(v['lower'] > 0 for v in cells.values()), 'comparisons': cells}
    result['local_utility_test_allowed'] = result['h2']['pass'] or any(result['h1'][f'natural_native:{f}']['pass'] for f in ('adamw', 'muon'))
    result['full_H4_training_allowed'] = False
    result['next_rule'] = 'A positive gate permits a separately frozen local utility test only. Full training requires independent utility evidence.'
    return result
