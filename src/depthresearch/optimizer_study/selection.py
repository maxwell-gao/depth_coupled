"""Fit fixed matrix models without access to final-role measurements."""
import numpy as np
from depthresearch.h1 import MatrixRidge, normalize_gram, spectral_errors
from .predict import BASELINES, CANDIDATES, TARGETS, features, native_target, identity_features


def fold(items, role, held_seed):
    return [q for q in items if q['role'] == role and q['depth'] in (8, 16)
            and q['seed'] != held_seed]


def encode(model):
    return {name: getattr(model, name).tolist() for name in ('mean', 'scale', 'coefficients')}


def decode(state):
    model = MatrixRidge()
    for name in ('mean', 'scale', 'coefficients'):
        setattr(model, name, np.asarray(state[name], dtype=float))
    return model


def fit_records(records):
    xs, ys, weights = [], [], []
    for x, target in records:
        xs.append(x); ys.append(target.ravel())
        weights.append(np.full(target.size, 1 / target.size))
    if not xs:
        raise ValueError('Empty fit fold.')
    return MatrixRidge().fit(xs, ys, weights, penalty=.1)


def h1_records(items, family, target_mode, method, shuffle=False):
    for q in items:
        for r in q['records']:
            yield features(q, r, family, method, shuffle), native_target(q, r, family, target_mode)[0]


def h2_records(items, kind):
    for q in items:
        for r in q['records']:
            for destination in (0, 1):
                for source in (0, 1):
                    target = normalize_gram(np.asarray(r['geometry'][f'{destination}_native_{source}']['common_metric_grams'][1])[1:, 1:])
                    yield identity_features(q['depth'], q['step'], destination, source, kind), target


def mean_error(model, records):
    errors = [spectral_errors(model.predict(x, len(y)), y)['primary'] for x, y in records]
    if not errors or not np.isfinite(errors).all():
        raise ValueError('Empty or nonfinite selection scores.')
    return float(np.mean(errors))


def select(items):
    if any(q['role'] not in ('fit', 'selection') for q in items):
        raise ValueError('Final-role measurements cannot enter selection.')
    result = {'h1': {}, 'h2': {}, 'penalty': .1, 'refit_on_selection': False}
    for seed in (11, 22, 33):
        train, validation = fold(items, 'fit', seed), fold(items, 'selection', seed)
        for target_mode in TARGETS:
            for family in (0, 1):
                models, scores = {}, {}
                for method in BASELINES + CANDIDATES:
                    for shuffle in ((False, True) if method in CANDIDATES else (False,)):
                        name = method + ('_shuffled' if shuffle else '')
                        model = fit_records(h1_records(train, family, target_mode, method, shuffle))
                        models[name] = encode(model)
                        scores[name] = mean_error(model, h1_records(validation, family, target_mode, method, shuffle))
                winner = min(CANDIDATES, key=lambda name: (scores[name], name))
                key = f'{target_mode}:{family}:{seed}'
                result['h1'][key] = {'models': models, 'selection_scores': scores, 'selected': winner}
        models, scores = {}, {}
        for kind in ('base', 'model', 'direction', 'full'):
            model = fit_records(h2_records(train, kind))
            models[kind] = encode(model)
            scores[kind] = mean_error(model, h2_records(validation, kind))
        result['h2'][str(seed)] = {'models': models, 'selection_scores': scores,
                                 'selected': min(('model', 'direction', 'full'), key=lambda name: (scores[name], name))}
    return result
