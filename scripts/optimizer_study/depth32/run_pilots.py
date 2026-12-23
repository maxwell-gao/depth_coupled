"""Run bounded depth32 cost pilots after the primary geometry queue."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    root = Path('results/optimizer_study')
    protocol = json.loads(Path('configs/optimizer_study/depth32/pilot_protocol.json').read_text())
    for name, expected in protocol['pilot_config_sha256'].items():
        assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == expected, name
    complete = root / 'geometry_complete.json'
    geometry_done = complete.exists() and json.loads(complete.read_text())['passed']
    processes = subprocess.check_output(
        ['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True
    ).strip()
    ready = geometry_done and not processes
    print(json.dumps({'geometry_complete': geometry_done, 'gpu_processes': processes,
                      'ready': ready, 'check_only': args.check_only}), flush=True)
    if args.check_only:
        return
    if not ready:
        raise RuntimeError('Primary geometry must finish and all GPUs must be free.')
    assert json.loads((root / 'scaling_analysis.json').read_text())['fourth_depth']['measurement_condition_pass']
    for family in ('adamw', 'muon'):
        name = f'depth32_pilot_{family}'
        if (root / name).exists():
            raise RuntimeError(f'Inspect the existing pilot before any further launch: {name}')
    for family in ('adamw', 'muon'):
        name = f'depth32_pilot_{family}'
        subprocess.run([
            sys.executable, 'scripts/optimizer_study/run_job.py', '--name', name,
            '--stage', 'scaling', '--gpus', '4', '--seconds', '360', '--',
            sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=4',
            'scripts/optimizer_study/train.py', '--config',
            f'configs/optimizer_study/depth32/pilot_{family}.json', '--out',
            str(root / name / 'model'),
        ], check=True)
    print('Both cost pilots ended. Audit their states, timing and memory before full training.', flush=True)


if __name__ == '__main__':
    main()
