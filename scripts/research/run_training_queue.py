"""Finish the fixed training grid. Stop on any failure; never retry a job."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

plan = json.loads(Path('configs/main_training.json').read_text())
python = sys.executable
for depth in plan['depths']:
    for seed in plan['seeds']:
        name = f'h1_train_d{depth}_s{seed}'
        run = Path('results')/name
        if run.exists():
            if not (run/'exit.json').exists():
                pid = int((run/'pid').read_text())
                proc = Path(f'/proc/{pid}/cmdline')
                if not proc.exists() or name not in proc.read_bytes().decode().replace('\x00', ' '):
                    raise RuntimeError(f'{name}: no verified live handle and no terminal record. Inspect manually.')
                print('Wait for existing job', name, pid, flush=True)
                while not (run/'exit.json').exists():
                    time.sleep(10)
                    if not proc.exists():
                        time.sleep(2)
                        if not (run/'exit.json').exists():
                            raise RuntimeError(f'{name}: handle disappeared without terminal record.')
            end = json.loads((run/'exit.json').read_text())
            if end['returncode'] != 0:
                raise RuntimeError(f'{name}: failed. Do not retry automatically.')
        else:
            command = [python, 'scripts/run_job.py', '--name', name, '--gpus', '4', '--seconds', str(plan['wall_limits_seconds_by_depth'][str(depth)]), '--',
                       python, '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=4', 'scripts/train.py',
                       '--train', 'data/wikitext103/train.bin', '--val', 'data/wikitext103/validation.bin', '--out', str(run/'model'),
                       '--vocab', str(plan['vocab']), '--width', str(plan['width']), '--layers', str(depth), '--heads', str(plan['heads']),
                       '--context', str(plan['context']), '--batch', str(plan['batch_per_gpu']), '--steps', str(plan['steps']),
                       '--eval-every', str(plan['validation_every']), '--save-every', '4096', '--seed', str(seed),
                       '--lr', str(plan['learning_rate']), '--warmup', str(plan['warmup_steps']), '--bf16']
            print('Launch', name, flush=True)
            subprocess.run(command, check=True, env={**os.environ, 'OMP_NUM_THREADS': '4'})
        metrics = [json.loads(line) for line in (run/'model/metrics.jsonl').read_text().splitlines()]
        if metrics[-1]['step'] != plan['steps'] or metrics[-1]['nominal_tokens'] != plan['tokens_per_run']:
            raise RuntimeError(f'{name}: incomplete training budget.')
        if not all((run/f'model/step_{step}.pt').exists() for step in plan['checkpoint_steps_for_h1']):
            raise RuntimeError(f'{name}: missing checkpoint.')
        print('Verified complete', name, flush=True)
print('Training grid complete. H1 probes and analysis remain.', flush=True)
