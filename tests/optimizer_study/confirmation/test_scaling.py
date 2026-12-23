"""Check fixed added-depth predictions and range restrictions."""
import pytest

from depthresearch.optimizer_study.confirmation.scaling import analyze
from depthresearch.optimizer_study.scaling import AXES, FORMS


def example():
    point = {'budget': 268435456., 'forms': {f: {form: {'predictions': [4., 3.8, 3.6, 3.5]}
                                              for form in FORMS} for f in ('adamw', 'muon')}}
    original = {'axes': {axis: {'points': [point]} for axis in AXES},
                'fourth_depth': {f: {'predicted_depth32_nll': {form: 3.5 for form in FORMS}}
                                 for f in ('adamw', 'muon')}}
    rows = [{**{axis: value for axis in AXES}, 'nll': loss}
            for value, loss in ((8192., 8.), (268435456., 3.5))]
    runs = {(f, s): rows for f in ('adamw', 'muon') for s in (11, 22, 33)}
    return original, runs


def test_all_forms_are_retained_and_checked_without_refit():
    original, runs = example()
    result = analyze(original, runs)
    for family in ('adamw', 'muon'):
        assert set(result['primary_final_tokens'][family]) == set(FORMS)
        assert all(v['all_three_absolute_errors_at_most_0_01'] for v in result['primary_final_tokens'][family].values())
    assert result['axes']['tokens'][0]['paired_muon_minus_adamw']['mean'] == 0


def test_wrong_form_prediction_fails_without_replacing_other_forms():
    original, runs = example()
    original['fourth_depth']['adamw']['predicted_depth32_nll']['constant'] = 3.6
    result = analyze(original, runs)
    assert not result['primary_final_tokens']['adamw']['constant']['all_three_absolute_errors_at_most_0_01']
    assert result['primary_final_tokens']['adamw']['inverse_depth']['all_three_absolute_errors_at_most_0_01']


def test_missing_run_is_not_complete_confirmation():
    original, runs = example()
    del runs['muon', 33]
    with pytest.raises(ValueError):
        analyze(original, runs)


def test_unsupported_compute_point_is_not_extrapolated():
    original, runs = example()
    original['axes']['gpu_seconds']['points'] = [{'budget': 1.}]
    result = analyze(original, runs)
    assert result['axes']['gpu_seconds'][0]['status'].startswith('Outside')
