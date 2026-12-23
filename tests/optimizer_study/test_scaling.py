"""Check scaling identities, bounded interpolation, and cost accounting."""
import numpy as np
import pytest
from depthresearch.optimizer_study.scaling import fit_form, trajectory, interpolate, first_crossing, analyze, FORMS


def test_fixed_form_and_no_extrapolation():
    fit = fit_form([8, 16, 24], 2 + 8 / np.array([8, 16, 24]), 'inverse_depth', [32])
    assert np.allclose(fit['coefficients'], [2, 8])
    assert np.isclose(fit['predictions'][0], 2.25)
    rows = [{'tokens': 10, 'nll': 4.}, {'tokens': 20, 'nll': 3.}]
    assert interpolate(rows, 'tokens', 15) == 3.5
    with pytest.raises(ValueError, match='Extrapolation'):
        interpolate(rows, 'tokens', 21)
    assert first_crossing(rows, 'tokens', 3.5)['cost'] == 15
    assert first_crossing(rows, 'tokens', 2.5)['cost'] is None


def test_total_cost_does_not_count_optimizer_twice():
    metrics = [{'step': i, 'tokens': i * 10, 'val_nll': 4. - i, 'estimated_training_flops': i * 100,
                'estimated_optimizer_flops': i * 10, 'estimated_evaluation_flops': i * 5,
                'wall_seconds': i * 10, 'world_size': 4, 'train_seconds': i * 8,
                'optimizer_seconds': i * 2, 'peak_allocated_gpu_bytes_max_rank': 100,
                'optimizer_state_bytes_max_rank': 20} for i in (1, 2)]
    complete = {'numerical_pass': True, 'steps': 2, 'wall_seconds': 22}
    rows = trajectory(metrics, complete, 25)
    assert rows[-1]['total_flops'] == 210
    assert rows[0]['gpu_seconds'] == 52
    assert rows[-1]['gpu_seconds'] == 100


def test_complete_grid_preserves_all_forms_and_negative_fourth_depth_rule():
    runs = {}
    for family in ('adamw', 'muon'):
        for depth in (8, 16, 24):
            for seed in (11, 22, 33):
                rows = []
                for step in (1, 2, 3):
                    loss = 4 - step * .2 + .1 * (family == 'adamw') + seed * .0001
                    rows.append({'tokens': step * 10, 'training_flops': step * 100 * depth,
                                 'total_flops': step * 110 * depth, 'gpu_seconds': step * depth, 'nll': loss})
                runs[family, depth, seed] = rows
    result = analyze(runs)
    assert not result['fourth_depth']['measurement_condition_pass']
    point = result['axes']['tokens']['points'][-1]
    assert set(point['forms']['muon']) == set(FORMS)
    assert np.isclose(point['paired_muon_minus_adamw']['24']['mean'], -.1)
    assert result['loss_crossings']['adamw:8:11']['tokens']['3.0']['status'] == 'not reached'
    with pytest.raises(ValueError, match='complete18-run'):
        analyze({})
