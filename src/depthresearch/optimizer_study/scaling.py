"""Compare all fixed depth forms on common observed budgets."""
import numpy as np

FORMS = ('constant', 'inverse_depth', 'inverse_square_depth', 'log_depth')
AXES = ('tokens', 'training_flops', 'total_flops', 'gpu_seconds')


def design(depths, form):
    x = np.asarray(depths, dtype=float)
    if form == 'constant':
        return np.ones((len(x), 1))
    transforms = {'inverse_depth': 1 / x, 'inverse_square_depth': 1 / x ** 2, 'log_depth': np.log(x)}
    return np.column_stack([np.ones(len(x)), transforms[form]])


def fit_form(depths, losses, form, predict_depths):
    coefficients = np.linalg.lstsq(design(depths, form), losses, rcond=None)[0]
    fitted = design(depths, form) @ coefficients
    return {'coefficients': coefficients.tolist(), 'residuals': (np.asarray(losses) - fitted).tolist(),
            'predictions': (design(predict_depths, form) @ coefficients).tolist()}


def trajectory(metrics, completion, elapsed_seconds):
    if not completion['numerical_pass'] or metrics[-1]['step'] != completion['steps']:
        raise ValueError('Incomplete or invalid training run.')
    overhead = elapsed_seconds - completion['wall_seconds']
    if overhead < -1e-6:
        raise ValueError('Wrapper time is less than model time.')
    rows = []
    for i, r in enumerate(metrics):
        wall = completion['wall_seconds'] if i == len(metrics) - 1 else r['wall_seconds']
        rows.append({'step': r['step'], 'tokens': r['tokens'], 'nll': r['val_nll'],
                     'training_flops': r['estimated_training_flops'],
                     'total_flops': r['estimated_training_flops'] + r['estimated_evaluation_flops'],
                     'gpu_seconds': r['world_size'] * (wall + max(overhead, 0)),
                     'train_gpu_seconds': r['world_size'] * r['train_seconds'],
                     'optimizer_gpu_seconds': r['world_size'] * r['optimizer_seconds'],
                     'peak_gpu_bytes': r['peak_allocated_gpu_bytes_max_rank'],
                     'optimizer_state_bytes': r['optimizer_state_bytes_max_rank']})
    for axis in AXES:
        values = np.asarray([r[axis] for r in rows])
        if not np.isfinite(values).all() or np.any(np.diff(values) <= 0):
            raise ValueError(f'Invalid cost axis: {axis}')
    if not np.isfinite([r['nll'] for r in rows]).all():
        raise ValueError('Nonfinite validation NLL.')
    return rows


def interpolate(rows, axis, budget):
    x = np.asarray([r[axis] for r in rows]); y = np.asarray([r['nll'] for r in rows])
    if budget < x[0] or budget > x[-1]:
        raise ValueError('Extrapolation is not permitted.')
    return float(np.interp(budget, x, y))


def first_crossing(rows, axis, target):
    for index, row in enumerate(rows):
        if row['nll'] <= target:
            if index == 0:
                return {'cost': row[axis], 'status': 'at or before first evaluation'}
            previous = rows[index - 1]
            fraction = (previous['nll'] - target) / (previous['nll'] - row['nll'])
            return {'cost': float(previous[axis] + fraction * (row[axis] - previous[axis])), 'status': 'interpolated first crossing'}
    return {'cost': None, 'status': 'not reached'}


def seed_interval(values):
    values = np.asarray(values, dtype=float)
    if values.shape != (3,):
        raise ValueError('Three paired seeds are required.')
    draws = np.random.default_rng(82419).choice(values, (2000, 3), replace=True).mean(1)
    low, high = np.quantile(draws, [.025, .975])
    return {'mean': float(values.mean()), 'lower': float(low), 'upper': float(high), 'per_seed': values.tolist()}


def analyze(runs):
    expected = {(f, d, s) for f in ('adamw', 'muon') for d in (8, 16, 24) for s in (11, 22, 33)}
    if set(runs) != expected:
        raise ValueError('The complete18-run grid is required.')
    output = {'axes': {}, 'loss_crossings': {}, 'fourth_depth': {}}
    for axis in AXES:
        low = max(rows[0][axis] for rows in runs.values()); high = min(rows[-1][axis] for rows in runs.values())
        if high <= low:
            output['axes'][axis] = {'status': 'No common range'}
            continue
        budgets = np.geomspace(low, high, 32); budgets[0] = low; budgets[-1] = high
        points = []
        for budget in budgets:
            losses = {k: interpolate(v, axis, budget) for k, v in runs.items()}
            point = {'budget': float(budget), 'forms': {}, 'heldout_depth24': {}, 'paired_muon_minus_adamw': {}}
            for family in ('adamw', 'muon'):
                means = [np.mean([losses[family, d, s] for s in (11, 22, 33)]) for d in (8, 16, 24)]
                point['forms'][family] = {form: fit_form([8, 16, 24], means, form, [8, 16, 24, 32]) for form in FORMS}
                point['heldout_depth24'][family] = {}
                for seed in (11, 22, 33):
                    fit_means = [np.mean([losses[family, d, s] for s in (11, 22, 33) if s != seed]) for d in (8, 16)]
                    point['heldout_depth24'][family][str(seed)] = {form: fit_form([8, 16], fit_means, form, [24])['predictions'][0] - losses[family, 24, seed] for form in FORMS}
            for depth in (8, 16, 24):
                point['paired_muon_minus_adamw'][str(depth)] = seed_interval([losses['muon', depth, s] - losses['adamw', depth, s] for s in (11, 22, 33)])
            points.append(point)
        output['axes'][axis] = {'status': 'Measured range with linear interpolation', 'points': points}
        if axis == 'tokens':
            for family in ('adamw', 'muon'):
                monotone = all(losses[family, 8, s] > losses[family, 16, s] > losses[family, 24, s] for s in (11, 22, 33))
                predictions = {form: points[-1]['forms'][family][form]['predictions'][-1] for form in FORMS}
                nonconstant = [predictions[f] for f in FORMS if f != 'constant']; spread = max(nonconstant) - min(nonconstant)
                output['fourth_depth'][family] = {'monotone_every_seed': monotone, 'predicted_depth32_nll': predictions,
                                                'nonconstant_spread': spread, 'informative': monotone and spread >= .01}
            output['fourth_depth']['measurement_condition_pass'] = all(output['fourth_depth'][f]['informative'] for f in ('adamw', 'muon'))
            output['fourth_depth']['launch_allowed'] = False
            output['fourth_depth']['next'] = 'Check cost and freeze predictions before any depth32 launch.'
    for key, rows in runs.items():
        output['loss_crossings'][':'.join(map(str, key))] = {axis: {str(target): first_crossing(rows, axis, target) for target in (3., 3.5, 4., 4.5, 5.)} for axis in AXES}
    return output
