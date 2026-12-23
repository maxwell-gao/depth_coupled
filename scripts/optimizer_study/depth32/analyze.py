"""Audit six completed depth32 runs and compare all frozen predictions."""
import datetime
import json
from pathlib import Path

from depthresearch.optimizer_study.analysis_io import digest
from depthresearch.optimizer_study.confirmation.scaling import analyze
from depthresearch.optimizer_study.scaling import trajectory


def main():
    root = Path('results/optimizer_study')
    config = Path('configs/optimizer_study/depth32')
    out = root / 'depth32_scaling_confirmation.json'
    if out.exists():
        raise FileExistsError(out)
    completion = json.loads((root / 'depth32_confirmation_complete.json').read_text())
    assert completion['passed'] and completion['runs'] == 6 and completion['matched_pairs'] == 3
    assert completion['checkpoint_count'] == 48
    for freeze_path in (config / 'confirmation_freeze.json', config / 'analysis_freeze.json'):
        freeze = json.loads(freeze_path.read_text())
        for path, expected in freeze['sha256'].items():
            assert digest(path) == expected, path
    protocol = json.loads((config / 'confirmation_protocol.json').read_text())
    original_path = root / 'scaling_analysis.json'
    assert digest(original_path) == protocol['all_axis_predictions_source_sha256']
    original = json.loads(original_path.read_text())
    for path, expected in original['input_sha256'].items():
        assert digest(path) == expected, path
    runs, hashes, identities = {}, {}, {}
    for family in ('adamw', 'muon'):
        for seed in (11, 22, 33):
            run = root / f'train_{family}_d32_s{seed}'
            paths = [run / p for p in ('model/metrics.jsonl', 'model/completion.json',
                                       'checkpoint_audit.json', 'exit.json', 'manifest.json')]
            hashes.update({str(p): digest(p) for p in paths})
            metrics = [json.loads(t) for t in paths[0].read_text().splitlines()]
            complete, audit, ended, manifest = [json.loads(p.read_text()) for p in paths[1:]]
            assert audit['passed'] and ended['returncode'] == 0 and not ended['timeout'] and manifest['gpus'] == 4
            assert complete['steps'] == 32768 and complete['tokens'] == 268435456
            assert len(audit['checkpoints']) == 8
            for item in audit['checkpoints']:
                path = run / f'model/step_{item["step"]}.pt'
                assert digest(path) == item['sha256']
                hashes[str(path)] = item['sha256']
            identity = [(r['step'], r['initial_sha256'], r['train_stream_sha256_by_rank']) for r in metrics]
            if seed in identities:
                assert identities[seed] == identity, 'Paired initialization or token stream differs.'
            identities[seed] = identity
            runs[family, seed] = trajectory(metrics, complete, ended['elapsed_seconds'])
    result = analyze(original, runs)
    result.update({'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   'original_scaling_sha256': digest(original_path), 'input_sha256': hashes,
                   'protocol_sha256': digest(config / 'confirmation_protocol.json'),
                   'analysis_freeze_sha256': digest(config / 'analysis_freeze.json'),
                   'trajectories': {f'{family}:32:{seed}': rows for (family, seed), rows in runs.items()}})
    with out.open('x') as handle:
        json.dump(result, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps({'saved': str(out), 'primary': result['primary_final_tokens']}), flush=True)


if __name__ == '__main__':
    main()
