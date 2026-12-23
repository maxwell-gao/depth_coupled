"""Save validation depth curves after all fresh matched runs pass audit."""
import datetime
import json
from pathlib import Path
from depthresearch.optimizer_study.analysis_io import digest
from depthresearch.optimizer_study.scaling import trajectory, analyze

root = Path('results/optimizer_study'); out = root / 'scaling_analysis.json'
if out.exists():
    raise FileExistsError(out)
complete = json.loads((root / 'main_training_complete.json').read_text())
if not complete['passed'] or complete['runs'] != 18 or complete['matched_pairs'] != 9:
    raise ValueError('Fresh matched training is incomplete.')
runs, hashes, identities = {}, {}, {}
for family in ('adamw', 'muon'):
    for depth in (8, 16, 24):
        for seed in (11, 22, 33):
            path = root / f'train_{family}_d{depth}_s{seed}'
            paths = [path / s for s in ('model/metrics.jsonl', 'model/completion.json', 'checkpoint_audit.json', 'exit.json', 'manifest.json')]
            hashes.update({str(p): digest(p) for p in paths})
            metrics = [json.loads(s) for s in paths[0].read_text().splitlines()]
            completion, audit, exit_record, manifest = [json.loads(p.read_text()) for p in paths[1:]]
            if not audit['passed'] or exit_record['returncode'] != 0 or manifest['gpus'] != 4:
                raise ValueError('Run audit failed.')
            if completion['steps'] != 32768 or completion['tokens'] != 268435456:
                raise ValueError('Training horizon differs.')
            identity = [(r['step'], r['initial_sha256'], r['train_stream_sha256_by_rank']) for r in metrics]
            pair = depth, seed
            if pair in identities and identities[pair] != identity:
                raise ValueError('Initial weights or training streams differ.')
            identities[pair] = identity
            runs[family, depth, seed] = trajectory(metrics, completion, exit_record['elapsed_seconds'])
result = analyze(runs)
ledger = [json.loads(s) for s in (root / 'gpu_ledger.jsonl').read_text().splitlines()]
ended = {r['name'] for r in ledger if r['event'] == 'end'}
result.update({'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'input_sha256': hashes,
               'protocol_sha256': digest('configs/optimizer_study/scaling_protocol.json'),
               'trajectories': {':'.join(map(str, key)): rows for key, rows in runs.items()},
               'research_gpu_hours_by_stage': {stage: sum(r['gpu_hours'] for r in ledger if r['event'] == 'end' and r['stage'] == stage)
                                               for stage in ('calibration', 'training', 'geometry', 'scaling', 'conditional')},
               'unfinished_reservations': [r for r in ledger if r['event'] == 'start' and r['name'] not in ended],
               'limits': json.loads(Path('configs/optimizer_study/scaling_protocol.json').read_text())})
with out.open('x') as f:
    json.dump(result, f, indent=2, allow_nan=False); f.write('\n')
print(json.dumps({'saved': str(out), 'fourth_depth': result['fourth_depth']}))
