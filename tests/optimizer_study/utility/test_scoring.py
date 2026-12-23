"""Check that utility gates reject missing controls and absent time overlap."""
import copy

import pytest

from depthresearch.optimizer_study.utility.scoring import charge_overhead, confirm, select_position


def branch(gain, initial=3., overhead=0.):
    return {'training_batch_sha256': [str(i) for i in range(64)],
            'points': [{'step': step, 'gpu_seconds': seconds + overhead,
                        'articles': [{'document_sha256': str(d), 'nll': initial + .01*d - gain*step/64}
                                     for d in range(3)]}
                       for step, seconds in ((0, 1.), (16, 2.), (64, 8.))]}


def cases():
    return [{'depth': 24, 'seed': seed, 'step': step, 'phase': 'confirmation', 'numerical_pass': True,
             'methods': {'candidate': branch(.2), 'controls': branch(.1),
                         'position:0.0': branch(.1), 'native_muon': branch(.1),
                         'native_adamw': branch(.1, 3.2)}}
            for seed in (11, 22, 33) for step in (20480, 28672)]


def test_local_gate_accepts_a_complete_strictly_positive_synthetic_effect():
    result = confirm(cases(), {'position_exponent': 0.})
    assert result['pass'] and result['full_training_allowed']
    assert all(v['lower'] > 0 for v in result['gain_per_gpu_second_comparisons'].values())


def test_preparation_cost_without_common_time_fails_the_gate():
    values = cases()
    for case in values:
        case['methods']['candidate'] = branch(.2, overhead=20.)
    result = confirm(values, {'position_exponent': 0.})
    assert not result['pass'] and not result['full_training_allowed']
    assert all(v['status'] == 'No common observed post-update time range.' for v in result['matched_time'].values())


def test_missing_seed_or_control_cannot_pass():
    with pytest.raises(ValueError):
        confirm(cases()[:-1], {'position_exponent': 0.})
    values = cases()
    del values[0]['methods']['controls']
    with pytest.raises(ValueError):
        confirm(values, {'position_exponent': 0.})
    values = cases()
    values[0]['numerical_pass'] = False
    with pytest.raises(ValueError):
        confirm(values, {'position_exponent': 0.})


def test_shared_and_wrapper_time_is_fully_charged_to_each_method():
    original = {'case_measured_seconds': 10., 'shared_unallocated_seconds': 2.,
                'numerical_pass': True, 'methods': {'candidate': branch(.2), 'native': branch(.1)}}
    snapshot = copy.deepcopy(original)
    result = charge_overhead(original, {'returncode': 0, 'timeout': False, 'elapsed_seconds': 13.})
    assert original == snapshot
    for name in original['methods']:
        assert result['methods'][name]['points'][-1]['gpu_seconds'] == 13.
    with pytest.raises(ValueError):
        charge_overhead(original, {'returncode': 0, 'timeout': False, 'elapsed_seconds': 9.})


def test_position_selection_uses_only_calibration_and_keeps_all_candidates():
    values = [{'depth': depth, 'seed': 11, 'step': 20480, 'phase': 'development',
               'methods': {f'position:{p}': branch(gain) for p,gain in ((-.5,.1),(0.,.2),(.5,.1))}}
              for depth in (8,16)]
    result = select_position(values)
    assert result['position_exponent'] == 0. and len(result['all_position_scores']) == 3
    values[0]['phase'] = 'confirmation'
    with pytest.raises(ValueError):
        select_position(values)
