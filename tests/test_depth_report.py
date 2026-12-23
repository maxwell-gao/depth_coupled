import json
from pathlib import Path
import subprocess
import sys


def test_descriptive_depth_report(tmp_path):
    script = Path('scripts/research/report_depth.py').resolve()
    plan = json.loads(Path('configs/main_training.json').read_text())
    (tmp_path/'configs').mkdir()
    (tmp_path/'configs/main_training.json').write_text(json.dumps(plan))
    for depth in (8, 16, 24):
        for seed in (11, 22, 33):
            run = tmp_path/f'results/h1_train_d{depth}_s{seed}'
            (run/'model').mkdir(parents=True)
            (run/'exit.json').write_text(json.dumps({'returncode': 0}))
            metrics = [{'step': 1, 'nominal_tokens': 8192, 'parameter_count': 1000, 'val_nll': 9.},
                       {'step': 32768, 'nominal_tokens': plan['tokens_per_run'], 'parameter_count': 1000, 'val_nll': 2+12/depth}]
            (run/'model/metrics.jsonl').write_text('\n'.join(json.dumps(m) for m in metrics))
    result = subprocess.run([sys.executable, str(script)], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    report = json.loads((tmp_path/'results/depth_comparison.json').read_text())
    assert len(report['rows']) == 9
    fit = report['descriptive_fits']['matched_tokens_nll']['inverse_depth']
    assert fit['mean_squared_residual'] < 1e-20
    assert abs(fit['coefficients'][0]-2) < 1e-10
    assert abs(fit['coefficients'][1]-12) < 1e-10
