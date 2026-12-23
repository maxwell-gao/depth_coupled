"""Apply fixed local utility gates with paired seed and article resampling."""
import copy

import numpy as np


def charge_overhead(case, ended):
    if ended['returncode'] != 0 or ended['timeout'] or not case['numerical_pass']:
        raise ValueError('A complete valid utility case is required.')
    outer = ended['elapsed_seconds'] - case['case_measured_seconds']
    if outer < -1e-6 or case['shared_unallocated_seconds'] < 0:
        raise ValueError('The utility cost record is inconsistent.')
    overhead = max(outer, 0.) + case['shared_unallocated_seconds']
    result = copy.deepcopy(case)
    for branch in result['methods'].values():
        for point in branch['points']:
            point['gpu_seconds'] += overhead
        times = [p['gpu_seconds'] for p in branch['points']]
        if not np.isfinite(times).all() or min(times) <= 0 or np.any(np.diff(times) <= 0):
            raise ValueError('The complete incremental cost must increase.')
    result['added_overhead_seconds_per_branch'] = overhead
    return result


def article_values(branch, step):
    points = [p for p in branch['points'] if p['step'] == step]
    if len(points) != 1:
        raise ValueError('Each required step needs one observation.')
    point = points[0]
    values = {r['document_sha256']: r['nll'] for r in point['articles']}
    if len(values) != len(point['articles']) or not np.isfinite(list(values.values())).all():
        raise ValueError('Article losses must be unique and finite.')
    return point['gpu_seconds'], values


def gains(branch):
    _, start = article_values(branch, 0)
    seconds, final = article_values(branch, 64)
    if set(start) != set(final) or seconds <= 0:
        raise ValueError('The paired loss and cost records differ.')
    return {doc: (start[doc] - final[doc]) / seconds for doc in start}


def select_position(cases):
    if {(c['depth'], c['seed'], c['step'], c['phase']) for c in cases} != {
            (8, 11, 20480, 'development'), (16, 11, 20480, 'development')} or len(cases) != 2:
        raise ValueError('Only the complete fixed calibration grid may select the position exponent.')
    scores = {}
    for exponent in (-.5, 0., .5):
        name = f'position:{exponent}'
        values = [float(np.mean(list(gains(c['methods'][name]).values()))) for c in cases]
        scores[exponent] = {'mean_gain_per_gpu_second': float(np.mean(values)), 'per_depth': values}
    selected = min(scores, key=lambda p: (-scores[p]['mean_gain_per_gpu_second'], abs(p), p))
    return {'scope': 'Calibration utility only; no confirmation result loaded.',
            'position_exponent': selected, 'all_position_scores': scores}


def interval(rows):
    seeds = sorted({r['seed'] for r in rows})
    if seeds != [11, 22, 33]:
        raise ValueError('All three paired training seeds are required.')
    docs = sorted({r['document_sha256'] for r in rows})
    index = {(r['seed'], r['document_sha256']): r['value'] for r in rows}
    if len(index) != len(rows) or len(index) != 3 * len(docs):
        raise ValueError('A complete paired seed and article grid is required.')
    values = np.array([[index[s, d] for d in docs] for s in seeds])
    if not np.isfinite(values).all():
        raise ValueError('Finite paired utility differences are required.')
    rng = np.random.default_rng(82419)
    draws = []
    for _ in range(2000):
        sampled_seeds = rng.integers(0, 3, 3)
        draws.append(np.mean([values[s, rng.integers(0, len(docs), len(docs))].mean()
                              for s in sampled_seeds]))
    low, high = np.quantile(draws, [.025, .975])
    return {'mean': float(values.mean()), 'lower': float(low), 'upper': float(high),
            'per_seed': {str(s): float(v.mean()) for s, v in zip(seeds, values)},
            'seeds': 3, 'articles': len(docs), 'replicates': 2000}


def interpolate_article(branch, document, budget):
    times, losses = [], []
    for step in (16, 64):
        seconds, values = article_values(branch, step)
        times.append(seconds)
        losses.append(values[document])
    if times[1] <= times[0] or budget < times[0] or budget > times[-1]:
        raise ValueError('Post-update cost extrapolation is forbidden.')
    return float(np.interp(budget, times, losses))


def confirm(cases, selection):
    expected = {(24, seed, step, 'confirmation') for seed in (11, 22, 33) for step in (20480, 28672)}
    if len(cases) != 6 or {(c['depth'], c['seed'], c['step'], c['phase']) for c in cases} != expected:
        raise ValueError('The complete independent local confirmation grid is required.')
    position = f'position:{float(selection["position_exponent"])}'
    required = {'candidate', 'controls', 'native_muon', 'native_adamw', position}
    for case in cases:
        if not case.get('numerical_pass', False):
            raise ValueError('A failed numerical case cannot enter the utility gate.')
        if set(case['methods']) != required:
            raise ValueError('A required control is absent or an unselected method was added.')
        batches = [b['training_batch_sha256'] for b in case['methods'].values()]
        if any(b != batches[0] for b in batches) or len(batches[0]) != 64:
            raise ValueError('Local branch training tokens are not paired.')
    rate_results, time_results, positive_seed_results = {}, {}, {}
    for step in (20480, 28672):
        subset = sorted([c for c in cases if c['step'] == step], key=lambda c: c['seed'])
        for baseline in ('native_muon', 'controls', position):
            rows = []
            for case in subset:
                candidate = gains(case['methods']['candidate'])
                control = gains(case['methods'][baseline])
                if set(candidate) != set(control):
                    raise ValueError('The candidate and control articles differ.')
                rows += [{'seed': case['seed'], 'document_sha256': d, 'value': candidate[d] - control[d]}
                         for d in candidate]
            rate_results[f'{step}:{baseline}'] = interval(rows)
        for case in subset:
            _, initial = article_values(case['methods']['candidate'], 0)
            _, final = article_values(case['methods']['candidate'], 64)
            positive_seed_results[f'{step}:{case["seed"]}'] = float(np.mean([initial[d] - final[d] for d in initial]))
        methods = ('candidate', 'native_muon', 'native_adamw')
        low = max(article_values(c['methods'][m], 16)[0] for c in subset for m in methods)
        high = min(article_values(c['methods'][m], 64)[0] for c in subset for m in methods)
        if high < low:
            time_results[str(step)] = {'pass': False, 'status': 'No common observed post-update time range.',
                                       'low': low, 'high': high}
            continue
        comparisons = {}
        for baseline in ('native_muon', 'native_adamw'):
            rows = []
            for case in subset:
                docs = article_values(case['methods']['candidate'], 64)[1]
                for doc in docs:
                    difference = (interpolate_article(case['methods'][baseline], doc, high) -
                                  interpolate_article(case['methods']['candidate'], doc, high))
                    rows.append({'seed': case['seed'], 'document_sha256': doc, 'value': difference})
            comparisons[baseline] = interval(rows)
        time_results[str(step)] = {'pass': all(v['lower'] > 0 for v in comparisons.values()),
                                   'status': 'Largest common observed post-update time.',
                                   'gpu_seconds': high, 'low': low, 'comparisons': comparisons}
    passed = (all(v['lower'] > 0 for v in rate_results.values()) and
              all(v > 0 for v in positive_seed_results.values()) and
              all(v['pass'] for v in time_results.values()))
    return {'pass': passed, 'gain_per_gpu_second_comparisons': rate_results,
            'candidate_nll_gain_per_seed': positive_seed_results, 'matched_time': time_results,
            'full_training_allowed': passed,
            'limits': 'Independent articles and checkpoints conditional on three existing training seeds. Repeated checkpoints and windows are paired. A local positive result does not establish a complete-training compute advantage.',
            'next': 'Freeze complete-training comparisons before launch.' if passed else
                    'Stop optimizer development. Preserve the failed local utility result; do not try another allocation.'}
