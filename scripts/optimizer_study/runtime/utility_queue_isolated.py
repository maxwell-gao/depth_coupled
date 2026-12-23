"""Run unchanged utility measurements through module entry points."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from depthresearch.optimizer_study.analysis_io import digest


def verify(mapping):
    for path, expected in mapping.items():
        assert digest(path) == expected, path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--phase', choices=('pilot', 'development', 'confirmation'), required=True)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    root = Path('results/optimizer_study')
    config = Path('configs/optimizer_study/utility')
    plan = json.loads((config / 'execution.json').read_text())
    freeze_path = config / ('pilot_freeze.json' if args.phase == 'pilot' else 'confirmation_freeze.json')
    verify(json.loads(freeze_path.read_text())['sha256'])
    completion = root / 'depth32_confirmation_complete.json'
    complete = completion.exists() and json.loads(completion.read_text())['passed']
    processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid', '--format=csv,noheader'], text=True).strip()
    ready = complete and not processes
    print(json.dumps({'phase': args.phase, 'depth32_complete': complete, 'gpu_processes': processes,
                      'ready': ready, 'check_only': args.check_only}), flush=True)
    if args.check_only:
        return
    assert ready, 'Complete depth32 confirmation and release all GPUs first.'
    assert json.loads((root / 'spectral_final_audit.json').read_text())['h1_gate_pass']['natural_native:muon']
    if args.phase != 'pilot':
        audit = json.loads((root / 'utility_pilot_audit.json').read_text())
        assert audit['passed'] and audit['cost_projection_pass']
    if args.phase == 'confirmation':
        verify(json.loads((root / 'utility_selection_freeze.json').read_text())['sha256'])
        assert not (root / 'utility_final.json').exists()
    amendment = json.loads(Path('configs/optimizer_study/utility/state_reference_amendment.json').read_text())
    verify(amendment['sha256'])
    jobs = [dict(j) for j in plan[args.phase]]
    if args.phase == 'pilot':
        for job in jobs:
            job['name'] += '_isolated1'
    assert all(not (root / j['name']).exists() for j in jobs), 'Inspect existing runs; do not restart automatically.'
    budget = json.loads(Path(plan['budget']).read_text())
    ledger = [json.loads(t) for t in (root / 'gpu_ledger.jsonl').read_text().splitlines()]
    ended = {r['name'] for r in ledger if r['event'] == 'end'}
    assert all(r['name'] in ended for r in ledger if r['event'] == 'start')
    charges = [r for r in ledger if r['event'] == 'end']
    reserve = sum((j['limit_seconds'] + 10) / 3600 for j in jobs)
    assert sum(r['gpu_hours'] for r in charges if r['stage'] == 'geometry') + reserve <= budget['stage_limits']['geometry']
    assert sum(r['gpu_hours'] for r in charges) + reserve + budget['historical_gpu_hours'] <= budget['total_gpu_hours']
    manifest = root / (f'utility_{args.phase}_isolated1_manifest.json' if args.phase == 'pilot' else f'utility_{args.phase}_manifest.json')
    entries = [{'phase': args.phase, 'path': str(root / j['name'] / 'measurements/result.json')} for j in jobs]
    with manifest.open('x') as handle:
        json.dump(entries, handle, indent=2)
        handle.write('\n')
    for job in jobs:
        verify(json.loads(freeze_path.read_text())['sha256'])
        command = [sys.executable, 'scripts/optimizer_study/depth32/run_confirmation_job.py',
                   '--name', job['name'], '--stage', 'geometry', '--gpus', '1',
                   '--seconds', str(job['limit_seconds']), '--', sys.executable,
                   '-m', 'scripts.optimizer_study.runtime.utility_case', '--phase', args.phase,
                   '--depth', str(job['depth']), '--seed', str(job['seed']), '--step', str(job['step']),
                   '--out', str(root / job['name'] / 'measurements')]
        print(json.dumps({'launch': job['name'], 'limit_seconds': job['limit_seconds']}), flush=True)
        subprocess.run(command, check=True)
        result = json.loads((root / job['name'] / 'measurements/result.json').read_text())
        assert result['numerical_pass']
    script = 'audit_pilot.py' if args.phase == 'pilot' else 'analyze.py'
    command = [sys.executable, '-m', f'scripts.optimizer_study.utility.{script[:-3]}', '--manifest', str(manifest)]
    if args.phase != 'pilot':
        command += ['--phase', args.phase]
    subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
