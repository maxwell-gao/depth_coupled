"""Check all frozen depth32 predictions without selecting a depth form."""
import numpy as np

from depthresearch.optimizer_study.scaling import AXES, FORMS, first_crossing, interpolate, seed_interval


def analyze(original, runs):
    expected = {(f, s) for f in ('adamw', 'muon') for s in (11, 22, 33)}
    if set(runs) != expected:
        raise ValueError('All six depth32 trajectories are required.')
    final_budget = original['axes']['tokens']['points'][-1]['budget']
    if final_budget != 268435456 or any(rows[-1]['tokens'] != final_budget for rows in runs.values()):
        raise ValueError('The fixed full token horizon is required.')
    result = {'primary_final_tokens': {}, 'axes': {}, 'loss_crossings': {}}
    for family in ('adamw', 'muon'):
        observed = [interpolate(runs[family, s], 'tokens', final_budget) for s in (11, 22, 33)]
        predictions = original['fourth_depth'][family]['predicted_depth32_nll']
        if set(predictions) != set(FORMS):
            raise ValueError('Keep all four original depth forms.')
        result['primary_final_tokens'][family] = {}
        for form in FORMS:
            prediction = predictions[form]
            errors = [prediction - value for value in observed]
            result['primary_final_tokens'][family][form] = {
                'prediction': prediction, 'observed_nll_per_seed': dict(zip(('11', '22', '33'), observed)),
                'signed_prediction_minus_observed': seed_interval(errors),
                'absolute_errors_per_seed': dict(zip(('11', '22', '33'), map(abs, errors))),
                'all_three_absolute_errors_at_most_0_01': all(abs(value) <= .01 for value in errors)}
    for axis in AXES:
        points = []
        for point in original['axes'][axis].get('points', []):
            budget = point['budget']
            supported = all(rows[0][axis] <= budget <= rows[-1][axis] for rows in runs.values())
            if not supported:
                points.append({'budget': budget, 'status': 'Outside the observed depth32 range. No extrapolation.'})
                continue
            values = {key: interpolate(rows, axis, budget) for key, rows in runs.items()}
            row = {'budget': budget, 'status': 'Common observed range.', 'families': {}}
            for family in ('adamw', 'muon'):
                row['families'][family] = {}
                for form in FORMS:
                    prediction = point['forms'][family][form]['predictions'][-1]
                    errors = [prediction - values[family, s] for s in (11, 22, 33)]
                    row['families'][family][form] = {'prediction': prediction,
                                                   'signed_errors': seed_interval(errors),
                                                   'mean_absolute_error': float(np.mean(np.abs(errors)))}
            row['paired_muon_minus_adamw'] = seed_interval([values['muon', s] - values['adamw', s] for s in (11, 22, 33)])
            points.append(row)
        result['axes'][axis] = points
    for (family, seed), rows in runs.items():
        result['loss_crossings'][f'{family}:32:{seed}'] = {
            axis: {str(target): first_crossing(rows, axis, target) for target in (3., 3.5, 4., 4.5, 5.)}
            for axis in AXES}
    result['limits'] = ('All original depth forms remain fixed. No form is selected or refitted. The0.01 NLL criterion was saved before full depth32 training. '
                        'Seed intervals condition on fixed validation windows. The new depth uses the same training seeds. '
                        'Neither four finite depths nor a small extrapolation residual identifies an asymptotic exponent or equal limiting solutions.')
    return result
