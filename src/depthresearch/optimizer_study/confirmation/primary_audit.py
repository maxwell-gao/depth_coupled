"""Check primary residual arithmetic without using the analysis function."""
import math

FAMILIES = ('adamw', 'muon')
SEEDS = ('11', '22', '33')
FORMS = ('constant', 'inverse_depth', 'inverse_square_depth', 'log_depth')


def audit_primary(predictions, observations, reported):
    assert set(predictions) == set(observations) == set(reported) == set(FAMILIES)
    rows = []
    for family in FAMILIES:
        assert set(predictions[family]) == set(reported[family]) == set(FORMS)
        assert set(observations[family]) == set(SEEDS)
        assert all(math.isfinite(v) for v in observations[family].values())
        for form in FORMS:
            prediction = predictions[family][form]
            assert math.isfinite(prediction)
            value = reported[family][form]
            assert value['prediction'] == prediction, 'The frozen prediction changed.'
            assert value['observed_nll_per_seed'] == observations[family]
            errors = {seed: prediction - observations[family][seed] for seed in SEEDS}
            absolute = {seed: abs(v) for seed, v in errors.items()}
            assert value['absolute_errors_per_seed'] == absolute
            passed = all(v <= .01 for v in absolute.values())
            assert value['all_three_absolute_errors_at_most_0_01'] is passed
            rows.append({'family': family, 'form': form, 'signed_errors': errors,
                         'absolute_errors': absolute, 'frozen_form_pass': passed})
    return rows
