"""Run the fixed probes after verified training completion. Never auto-retry."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

p = argparse.ArgumentParser()
p.add_argument('--training-queue-pid', required=True, type=int)
p.add_argument('--schedule', default='configs/probe_schedule.json')
p.add_argument('--freeze', default='configs/analysis_freeze.json')
a = p.parse_args()
plan = json.loads(Path(a.schedule).read_text())
freeze = json.loads(Path(a.freeze).read_text())

def verify_source():
    for path, digest in freeze['sha256'].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise RuntimeError(f'Frozen analysis source changed: {path}')

verify_source()
proc = Path(f'/proc/{a.training_queue_pid}/cmdline')
if proc.exists():
    if 'scripts/research/run_training_queue.py' not in proc.read_bytes().decode():
        raise RuntimeError('The given process is not the training queue.')
    print('Wait for verified training queue', a.training_queue_pid, flush=True)
    while proc.exists():
        time.sleep(15)
for depth in (8, 16, 24):
    for seed in (11, 22, 33):
        run = Path(f'results/h1_train_d{depth}_s{seed}')
        if not (run/'exit.json').exists() or json.loads((run/'exit.json').read_text())['returncode'] != 0:
            raise RuntimeError(f'Training did not finish successfully: {run}')
        metrics = [json.loads(line) for line in (run/'model/metrics.jsonl').read_text().splitlines()]
        if metrics[-1]['step'] != 32768:
            raise RuntimeError(f'Incomplete training: {run}')
for job in plan['jobs']:
    verify_source()
    run = Path('results')/job['name']
    if run.exists():
        if not (run/'exit.json').exists() or json.loads((run/'exit.json').read_text())['returncode'] != 0:
            raise RuntimeError(f'Existing job is active, incomplete, or failed: {run}')
    else:
        print('Launch', job['name'], flush=True)
        command = [sys.executable, 'scripts/run_job.py', '--name', job['name'], '--gpus', '1', '--seconds', '900', '--',
                   sys.executable, 'scripts/probe.py', '--checkpoint', job['checkpoint'],
                   '--train-tokens', 'data/wikitext103/train.bin', '--tokens', job['tokens'],
                   '--out', str(run/'probe.json'), '--batch', '2', '--batches', '16', '--seed', str(job['direction_seed']),
                   '--document-seed', '325', '--save-logits', '--logit-positions', '8']
        if 'numerics' in plan:
            command += ['--probe-dtype', plan['numerics']['probe_dtype'], '--scales'] + [str(h) for h in plan['numerics']['scales']]
        subprocess.run(command, check=True, env={**os.environ, 'OMP_NUM_THREADS': '4'})
    result = json.loads((run/'probe.json').read_text())
    if not result['numerical_pass']:
        raise RuntimeError(f'Numerical failure: {run}. Stop before H1 interpretation.')
    print('Numerical gate passed', job['name'], flush=True)
print('All probes complete. Frozen analysis can now be run.', flush=True)
