"""Audit depth32 cost pilots without selecting settings from their loss."""
import datetime
import json
import math
from pathlib import Path

import torch

from depthresearch.optimizer_study.analysis_io import digest


def finite(value):
    if torch.is_tensor(value):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite(item) for item in value)
    if isinstance(value, float):
        return math.isfinite(value)
    return True


def main():
    root = Path('results/optimizer_study')
    protocol_path = Path('configs/optimizer_study/depth32/pilot_protocol.json')
    protocol = json.loads(protocol_path.read_text())
    summaries = {}
    identities = []
    streams = []
    for family in ('adamw', 'muon'):
        config_path = Path(f'configs/optimizer_study/depth32/pilot_{family}.json')
        assert digest(config_path) == protocol['pilot_config_sha256'][str(config_path)]
        config = json.loads(config_path.read_text())
        run = root / f'depth32_pilot_{family}'
        ended = json.loads((run / 'exit.json').read_text())
        assert ended['returncode'] == 0 and not ended['timeout']
        complete = json.loads((run / 'model/completion.json').read_text())
        assert complete['numerical_pass'] and complete['steps'] == 512
        assert complete['tokens'] == 512 * 8192
        rows = [json.loads(line) for line in (run / 'model/metrics.jsonl').read_text().splitlines()]
        assert [row['step'] for row in rows] == [1, 128, 256, 384, 512]
        assert finite(rows) and all(row['world_size'] == 4 for row in rows)
        assert all(row['actual_update_norms'] for row in rows)
        path = run / 'model/step_512.pt'
        checkpoint = torch.load(path, map_location='cpu', weights_only=False)
        assert checkpoint['step'] == 512 and checkpoint['config'] == config
        assert checkpoint['initial_sha256'] == complete['initial_sha256']
        assert finite(checkpoint['model']) and finite(checkpoint['optimizer'])
        assert len(checkpoint['rng_by_rank']) == 4
        adam = checkpoint['optimizer']['adam']['state']
        assert adam and all(float(value['step']) == 512 for value in adam.values())
        matrix = checkpoint['optimizer']['matrix']
        if family == 'muon':
            assert matrix and matrix['state']
            assert all(value['step'] == 512 for value in matrix['state'].values())
        else:
            assert matrix is None
        initial = torch.load(run / 'model/initial.pt', map_location='cpu', weights_only=False)
        assert initial['config'] == config and initial['initial_sha256'] == complete['initial_sha256']
        assert finite(initial['model'])
        identities.append(complete['initial_sha256'])
        streams.append([row['train_stream_sha256_by_rank'] for row in rows])
        assert streams[-1][-1] == complete['training_stream_sha256_by_rank']
        tail = [row for row in rows if row['step'] >= 256]
        seconds_per_step = max((b['train_seconds'] - a['train_seconds']) / (b['step'] - a['step'])
                               for a, b in zip(tail, tail[1:]))
        assert seconds_per_step > 0
        # Keep a conservative estimate that includes all pilot overhead per step.
        full_seconds = max(ended['elapsed_seconds'] / 512, seconds_per_step) * 32768
        summaries[family] = {
            'passed': True, 'config_sha256': digest(config_path),
            'checkpoint_sha256': digest(path), 'initial_file_sha256': digest(run / 'model/initial.pt'),
            'completion_sha256': digest(run / 'model/completion.json'),
            'metrics_sha256': digest(run / 'model/metrics.jsonl'),
            'gpu_hours': ended['gpu_hours'], 'tail_train_seconds_per_step': seconds_per_step,
            'peak_allocated_gpu_bytes_max_rank': max(row['peak_allocated_gpu_bytes_max_rank'] for row in rows),
            'optimizer_state_bytes_max_rank': rows[-1]['optimizer_state_bytes_max_rank'],
            'full_run_seconds_upper_estimate': full_seconds,
            'three_full_runs_estimated_gpu_hours': 3 * full_seconds * 4 / 3600,
            'full_run_hard_seconds_proposal': math.ceil(1.25 * full_seconds + 120),
        }
        del checkpoint, initial
    assert identities[0] == identities[1] and streams[0] == streams[1]
    result = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'passed': True,
              'protocol_sha256': digest(protocol_path), 'matched_initialization_and_token_streams': True,
              'families': summaries, 'full_training_launch_allowed': False,
              'next': 'Review the scaling budget and freeze six full-run configs and predictions before launch.',
              'limits': 'Two short cost pilots do not confirm a depth law. No setting is selected from pilot loss.'}
    with (root / 'depth32_pilot_audit.json').open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()
