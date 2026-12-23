"""Run the frozen depth32 confirmation and audit all saved states."""
import argparse
import datetime
import json
import math
import subprocess
import sys
from pathlib import Path

import torch

from depthresearch.optimizer_study.analysis_io import digest


ROOT = Path('results/optimizer_study')
CONFIG = Path('configs/optimizer_study/depth32')


def finite(value):
    if torch.is_tensor(value):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite(v) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


def verify(freeze):
    for path, expected in freeze['sha256'].items():
        assert digest(path) == expected, path


def audit(job):
    run = ROOT / job['name']
    config = json.loads(Path(job['config']).read_text())
    ended = json.loads((run / 'exit.json').read_text())
    complete = json.loads((run / 'model/completion.json').read_text())
    assert ended['returncode'] == 0 and not ended['timeout']
    assert complete['numerical_pass'] and complete['steps'] == 32768
    assert complete['tokens'] == 268435456
    rows = [json.loads(t) for t in (run / 'model/metrics.jsonl').read_text().splitlines()]
    assert [r['step'] for r in rows] == [1] + list(range(1024, 32769, 1024))
    assert finite(rows) and all(r['world_size'] == 4 and len(r['actual_update_norms']) == 33 for r in rows)
    assert rows[-1]['train_stream_sha256_by_rank'] == complete['training_stream_sha256_by_rank']
    initial = torch.load(run / 'model/initial.pt', map_location='cpu', weights_only=False)
    assert initial['config'] == config and initial['initial_sha256'] == complete['initial_sha256']
    assert finite(initial['model'])
    del initial
    checkpoints = []
    for step in config['save_steps']:
        path = run / f'model/step_{step}.pt'
        ck = torch.load(path, map_location='cpu', weights_only=False)
        assert ck['step'] == step and ck['config'] == config
        assert ck['initial_sha256'] == complete['initial_sha256']
        assert finite(ck['model']) and finite(ck['optimizer']) and len(ck['rng_by_rank']) == 4
        adam = ck['optimizer']['adam']['state']
        assert adam and all(float(v['step']) == step for v in adam.values())
        matrix = ck['optimizer']['matrix']
        if config['optimizer']['family'] == 'muon':
            assert matrix and matrix['state'] and all(v['step'] == step for v in matrix['state'].values())
        else:
            assert matrix is None
        checkpoints.append({'step': step, 'sha256': digest(path), 'state_finite': True})
        del ck
    result = {'passed': True, 'initial_sha256': complete['initial_sha256'],
              'training_stream_sha256_by_rank': complete['training_stream_sha256_by_rank'],
              'metrics_sha256': digest(run / 'model/metrics.jsonl'),
              'completion_sha256': digest(run / 'model/completion.json'), 'checkpoints': checkpoints}
    with (run / 'checkpoint_audit.json').open('x') as handle:
        json.dump(result, handle, indent=2)
        handle.write('\n')
    return result, [row['train_stream_sha256_by_rank'] for row in rows]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    freeze = json.loads((CONFIG / 'confirmation_freeze.json').read_text())
    verify(freeze)
    protocol = json.loads((CONFIG / 'confirmation_protocol.json').read_text())
    assert json.loads((ROOT / 'depth32_pilot_audit.json').read_text())['passed']
    assert json.loads((ROOT / 'spectral_final_audit.json').read_text())['passed']
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
    assert not processes, processes
    assert all(not (ROOT / j['name']).exists() for j in protocol['jobs'])
    budget = json.loads((CONFIG / 'confirmation_budget.json').read_text())
    ledger = [json.loads(t) for t in (ROOT / 'gpu_ledger.jsonl').read_text().splitlines()]
    ended = {r['name'] for r in ledger if r['event'] == 'end'}
    assert all(r['name'] in ended for r in ledger if r['event'] == 'start')
    charges = [r for r in ledger if r['event'] == 'end']
    reserve = protocol['cost']['hard_reserved_gpu_hours']
    assert sum(r['gpu_hours'] for r in charges if r['stage'] == 'scaling') + reserve <= budget['stage_limits']['scaling']
    assert sum(r['gpu_hours'] for r in charges) + budget['historical_gpu_hours'] + reserve <= budget['total_gpu_hours']
    print(json.dumps({'preflight_pass': True, 'check_only': args.check_only, 'hard_reserved_gpu_hours': reserve}), flush=True)
    if args.check_only:
        return
    pairs = {}
    audits = []
    for job in protocol['jobs']:
        verify(freeze)
        run = ROOT / job['name']
        command = [sys.executable, 'scripts/optimizer_study/depth32/run_confirmation_job.py',
                   '--name', job['name'], '--stage', 'scaling', '--gpus', '4',
                   '--seconds', str(job['limit_seconds']), '--', sys.executable,
                   '-m', 'torch.distributed.run', '--standalone', '--nproc_per_node=4',
                   'scripts/optimizer_study/train.py', '--config', job['config'], '--out', str(run / 'model')]
        print(json.dumps({'launch': job['name'], 'expected_seconds': job['expected_seconds']}), flush=True)
        subprocess.run(command, check=True)
        result, streams = audit(job)
        seed = json.loads(Path(job['config']).read_text())['seed']
        identity = (result['initial_sha256'], result['training_stream_sha256_by_rank'], streams)
        if seed in pairs:
            assert identity == pairs[seed], 'Paired initial values or token streams differ.'
        pairs[seed] = identity
        audits.append({'run': job['name'], **result})
        (ROOT / 'depth32_confirmation_progress.json').write_text(json.dumps(audits, indent=2) + '\n')
    result = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'passed': True,
              'runs': 6, 'matched_pairs': 3, 'checkpoint_count': 48,
              'freeze_sha256': digest(CONFIG / 'confirmation_freeze.json')}
    with (ROOT / 'depth32_confirmation_complete.json').open('x') as handle:
        json.dump(result, handle, indent=2)
        handle.write('\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
