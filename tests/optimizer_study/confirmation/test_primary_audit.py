"""Check that the audit cannot hide a failed seed or a changed prediction."""
import copy
import pytest
from depthresearch.optimizer_study.confirmation.primary_audit import audit_primary, FORMS


def example():
    predictions = {f: {form: 1. for form in FORMS} for f in ('adamw', 'muon')}
    observed = {f: {'11': 1., '22': 1., '33': .98} for f in predictions}
    reported = {f: {form: {'prediction': 1., 'observed_nll_per_seed': observed[f],
                          'absolute_errors_per_seed': {s: abs(1.-v) for s, v in observed[f].items()},
                          'all_three_absolute_errors_at_most_0_01': False} for form in FORMS} for f in predictions}
    return predictions, observed, reported


def test_valid_negative_forms_remain_valid_audit_results():
    rows = audit_primary(*example())
    assert len(rows) == 8 and not any(v['frozen_form_pass'] for v in rows)


def test_mean_error_cannot_replace_the_all_seed_rule():
    predictions, observed, reported = example()
    reported['adamw']['constant']['all_three_absolute_errors_at_most_0_01'] = True
    with pytest.raises(AssertionError):
        audit_primary(predictions, observed, reported)


def test_changed_prediction_or_missing_seed_is_rejected():
    predictions, observed, reported = example()
    changed = copy.deepcopy(reported)
    changed['muon']['inverse_depth']['prediction'] = .99
    with pytest.raises(AssertionError):
        audit_primary(predictions, observed, changed)
    del observed['muon']['33']
    with pytest.raises(AssertionError):
        audit_primary(predictions, observed, reported)


def test_the_inclusive_bound_accepts_a_valid_positive_form():
    predictions = {f: {form: 0. for form in FORMS} for f in ('adamw', 'muon')}
    observed = {f: {'11': .01, '22': .01, '33': .01} for f in predictions}
    reported = {f: {form: {'prediction': 0., 'observed_nll_per_seed': observed[f],
                          'absolute_errors_per_seed': {s: .01 for s in observed[f]},
                          'all_three_absolute_errors_at_most_0_01': True} for form in FORMS} for f in predictions}
    assert all(v['frozen_form_pass'] for v in audit_primary(predictions, observed, reported))
