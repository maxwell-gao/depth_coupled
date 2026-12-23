"""Exercise the complete design with artificial matrices, never research data."""
import json
from pathlib import Path
import subprocess
import sys
import numpy as np
import pytest


@pytest.mark.parametrize('numerics_v2', [False, True])
def test_full_analysis_pipeline(tmp_path, numerics_v2):
    data = {'splits': {s: {'sha256': s} for s in ('train', 'calibration', 'test')}}
    data_path = tmp_path/'data.json'; data_path.write_text(json.dumps(data))
    manifest = []
    for role, depths, steps in [('fit', (8, 16), (4096, 8192)), ('test', (8, 16, 24), (16384, 32768))]:
        for depth in depths:
            for seed in (11, 22, 33):
                for step in steps:
                    for direction in (991, 1991):
                        matrix = (np.eye(depth+1)+np.ones((depth+1, depth+1))).tolist()
                        controls = {'gradient_norms': [1.]*(depth+1), 'update_norms': [0.1]*(depth+1),
                                    'training_batch_sha256': str(direction),
                                    'weight_spectra': [{'hill_alpha': 2., 'effective_rank': 4., 'top_share': 0.3, 'frobenius_squared': 2.}]*(depth+1),
                                    'sampled_fisher_trace_draws': [[0.01]*(depth+1)]*4}
                        records = [{'document_sha256': f'{role}_{d}', 'readout_covariance': np.eye(depth).tolist(),
                                    'token_batch_sha256': f'{role}_{d}_window',
                                    'relative_block_gram_difference': [0., 0., 0.],
                                    'readout_nll': [4.]*depth, 'fisher_grams': [matrix]*3, 'relative_gram_difference': [0., 0., 0.]} for d in range(16)]
                        probe = {'checkpoint_step': step, 'checkpoint_sha256': f'{depth}_{seed}_{step}',
                                 'model_config': {'layers': depth, 'seed': seed, 'context': 128},
                                 'arguments': {'scales': [0.001, 0.002, 0.004] if numerics_v2 else [0.25, 0.5, 1.0],
                                               'probe_dtype': 'float64' if numerics_v2 else 'float32', 'seed': direction, 'batch': 2},
                                 'directions': controls, 'records': records, 'numerical_pass': True,
                                 'token_sources': {'direction': {'sha256': 'train'}, 'measurement': {'sha256': 'calibration' if role == 'fit' else 'test'}}}
                        path = tmp_path/f'{role}_{depth}_{seed}_{step}_{direction}.json'
                        path.write_text(json.dumps(probe)); manifest.append({'path': str(path), 'role': role})
    manifest_path = tmp_path/'manifest.json'; manifest_path.write_text(json.dumps(manifest))
    out = tmp_path/'analysis.json'
    command = [sys.executable, 'scripts/research/analyze_h1.py', '--manifest', str(manifest_path), '--out', str(out), '--data-manifest', str(data_path)]
    if numerics_v2:
        command += ['--numerics-plan', 'configs/h1_numerics_v2.json']
    result = subprocess.run(command, capture_output=True, text=True, timeout=120)
    assert result.returncode == 0, result.stderr
    report = json.loads(out.read_text())
    assert len(report['rows']) == 576
    assert set(report['fitted_models']) == {'11', '22', '33'}
    assert not report['h1_gate_pass']  # Constant correlation already predicts this artificial target.
    manifest_path.write_text(json.dumps(manifest[:-1]))
    command[command.index('--out')+1] = str(tmp_path/'incomplete.json')
    result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    assert result.returncode != 0 and 'Incomplete probe design' in result.stderr
    assert not (tmp_path/'incomplete.json').exists()
