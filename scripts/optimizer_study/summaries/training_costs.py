"""Summarize completed native training with all recorded costs."""
from pathlib import Path
from datetime import datetime, timezone
import csv
import hashlib
import json
import statistics
from depthresearch.optimizer_study.reporting.costs import telemetry

root = Path('results/optimizer_study')
assert json.loads((root / 'main_training_complete.json').read_text())['passed']
rows, hashes = [], {}
for family in ('adamw', 'muon'):
    for depth in (8, 16, 24):
        for seed in (11, 22, 33):
            name = f'train_{family}_d{depth}_s{seed}'
            folder = root / name
            paths = {key: folder / path for key, path in {
                'exit': 'exit.json', 'manifest': 'manifest.json', 'metrics': 'model/metrics.jsonl',
                'completion': 'model/completion.json', 'audit': 'checkpoint_audit.json'}.items()}
            loaded = {}
            for key, path in paths.items():
                raw = path.read_bytes()
                hashes[str(path)] = hashlib.sha256(raw).hexdigest()
                loaded[key] = [json.loads(v) for v in raw.splitlines()] if key == 'metrics' else json.loads(raw)
            ended, complete, manifest = loaded['exit'], loaded['completion'], loaded['manifest']
            assert ended['returncode'] == 0 and not ended['timeout']
            assert complete['numerical_pass'] and loaded['audit']['passed']
            assert complete['steps'] == 32768 and complete['tokens'] == 268435456
            last = loaded['metrics'][-1]
            assert last['step'] == 32768 and len(loaded['metrics']) == 33
            assert abs(ended['gpu_hours'] - ended['elapsed_seconds'] * manifest['gpus'] / 3600) < 1e-9
            device_stats = telemetry(folder / 'gpu_telemetry.csv', manifest['cuda_visible_devices'].split(','))
            row = {'name': name, 'family': family, 'depth': depth, 'seed': seed,
                   'tokens': complete['tokens'], 'final_validation_nll': last['val_nll'],
                   'wrapper_seconds': ended['elapsed_seconds'], 'gpu_hours': ended['gpu_hours'],
                   'tokens_per_wrapper_second': complete['tokens'] / ended['elapsed_seconds'],
                   'estimated_training_flops': last['estimated_training_flops'],
                   'estimated_optimizer_flops_in_training': last['estimated_optimizer_flops'],
                   'estimated_evaluation_flops': last['estimated_evaluation_flops'],
                   'train_seconds': last['train_seconds'], 'optimizer_seconds_within_train': complete['optimizer_seconds'],
                   'evaluation_seconds': last['evaluation_seconds'], 'checkpoint_seconds': complete['checkpoint_seconds'],
                   'peak_allocated_gpu_bytes': last['peak_allocated_gpu_bytes_max_rank'],
                   'optimizer_state_bytes': last['optimizer_state_bytes_max_rank'],
                   'mean_device_utilization_percent': statistics.mean(v['time_weighted_utilization_percent'] for v in device_stats.values()),
                   'peak_sampled_device_memory_MiB': max(v['peak_sampled_memory_MiB'] for v in device_stats.values())}
            assert row['optimizer_seconds_within_train'] <= row['train_seconds']
            rows.append(row)
groups = []
metrics = ('final_validation_nll', 'wrapper_seconds', 'gpu_hours', 'estimated_training_flops',
           'mean_device_utilization_percent', 'peak_allocated_gpu_bytes', 'optimizer_state_bytes')
for family in ('adamw', 'muon'):
    for depth in (8, 16, 24):
        selected = [v for v in rows if v['family'] == family and v['depth'] == depth]
        groups.append({'family': family, 'depth': depth,
                       'statistics': {m: {'mean': statistics.mean(v[m] for v in selected),
                                          'minimum': min(v[m] for v in selected),
                                          'maximum': max(v[m] for v in selected)} for m in metrics}})
paired = []
for depth in (8, 16, 24):
    for seed in (11, 22, 33):
        a = next(v for v in rows if v['family'] == 'adamw' and v['depth'] == depth and v['seed'] == seed)
        b = next(v for v in rows if v['family'] == 'muon' and v['depth'] == depth and v['seed'] == seed)
        paired.append({'depth': depth, 'seed': seed, 'final_token_muon_minus_adamw_nll': b['final_validation_nll'] - a['final_validation_nll']})
out = root / 'tables/training'
out.mkdir(exist_ok=False)
with (out / 'native_runs.csv').open('w') as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
result = {'utc': datetime.now(timezone.utc).isoformat(), 'rows': rows, 'groups': groups, 'paired': paired,
          'input_sha256': hashes, 'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
          'limits': 'Native training only. Research probes and development costs are separate. Fixed final tokens do not imply fixed compute. Group ranges are not confidence intervals. Optimizer FLOPs and seconds are already included in training. PyTorch allocated peak and sampled device memory are different measures. Device utilization is not FLOP utilization.'}
(out / 'summary.json').write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps({'runs': len(rows), 'groups': len(groups), 'gpu_hours': sum(v['gpu_hours'] for v in rows),
                  'final_token_muon_minus_adamw': [v['final_token_muon_minus_adamw_nll'] for v in paired]}))
