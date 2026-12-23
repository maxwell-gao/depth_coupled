"""Audit raw depth32 inputs and reproduce the complete frozen analysis."""
from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

from depthresearch.optimizer_study.confirmation.primary_audit import audit_primary
from depthresearch.optimizer_study.confirmation.scaling import analyze
from depthresearch.optimizer_study.scaling import trajectory


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    root = Path('results/optimizer_study')
    config = Path('configs/optimizer_study/depth32')
    source = root / 'depth32_scaling_confirmation.json'
    data = json.loads(source.read_text())
    complete = json.loads((root / 'depth32_confirmation_complete.json').read_text())
    assert complete['passed'] and complete['runs'] == 6 and complete['checkpoint_count'] == 48
    protocol_path = config / 'confirmation_protocol.json'
    protocol = json.loads(protocol_path.read_text())
    assert sha(protocol_path) == data['protocol_sha256']
    assert sha(root / 'scaling_analysis.json') == data['original_scaling_sha256'] == protocol['all_axis_predictions_source_sha256']
    assert sha(config / 'analysis_freeze.json') == data['analysis_freeze_sha256']
    for name in ('confirmation_freeze.json', 'analysis_freeze.json'):
        for path, expected in json.loads((config / name).read_text())['sha256'].items():
            assert sha(path) == expected, path
    for path, expected in data['input_sha256'].items():
        assert sha(path) == expected, path
    original = json.loads((root / 'scaling_analysis.json').read_text())
    observations, runs, identities = {}, {}, {}
    for family in ('adamw', 'muon'):
        observations[family] = {}
        for seed in (11, 22, 33):
            folder = root / f'train_{family}_d32_s{seed}'
            metrics = [json.loads(v) for v in (folder / 'model/metrics.jsonl').read_text().splitlines()]
            saved = json.loads((folder / 'model/completion.json').read_text())
            ended = json.loads((folder / 'exit.json').read_text())
            manifest = json.loads((folder / 'manifest.json').read_text())
            state_audit = json.loads((folder / 'checkpoint_audit.json').read_text())
            assert state_audit['passed'] and len(state_audit['checkpoints']) == 8
            assert ended['returncode'] == 0 and not ended['timeout'] and saved['numerical_pass']
            assert saved['steps'] == metrics[-1]['step'] == 32768
            assert saved['tokens'] == metrics[-1]['tokens'] == 268435456
            assert [v['step'] for v in metrics] == [1] + list(range(1024, 32769, 1024))
            assert datetime.fromisoformat(protocol['utc']) < datetime.fromisoformat(manifest['utc'])
            identity = [(v['step'], v['initial_sha256'], v['train_stream_sha256_by_rank']) for v in metrics]
            if seed in identities:
                assert identities[seed] == identity
            identities[seed] = identity
            observations[family][str(seed)] = metrics[-1]['val_nll']
            runs[family, seed] = trajectory(metrics, saved, ended['elapsed_seconds'])
    predictions = {f: protocol['predictions'][f]['predicted_depth32_nll'] for f in ('adamw', 'muon')}
    for family in predictions:
        assert predictions[family] == original['fourth_depth'][family]['predicted_depth32_nll']
    primary = audit_primary(predictions, observations, data['primary_final_tokens'])
    repeated = analyze(original, runs)
    for key in ('primary_final_tokens', 'axes', 'loss_crossings', 'limits'):
        assert repeated[key] == data[key], key
    output = {'utc': datetime.now(timezone.utc).isoformat(), 'passed': True,
              'analysis_sha256': sha(source), 'script_sha256': sha(__file__),
              'independent_primary_source_sha256': sha('src/depthresearch/optimizer_study/confirmation/primary_audit.py'),
              'verified_analysis_inputs': len(data['input_sha256']), 'primary_rows': primary,
              'scope': 'Independent primary arithmetic uses raw final metric values and all frozen predictions. All 24 absolute residuals and eight form flags match. Protocol time precedes each full run. Paired streams and all referenced input byte hashes match. Complete secondary output and bootstrap intervals reproduce with the frozen analysis function. Full checkpoint state audits are reused; this check verifies their input file identities and does not reload every model tensor. Audit validity is distinct from form success.'}
    with (root / 'depth32_scaling_confirmation_audit.json').open('x') as handle:
        json.dump(output, handle, indent=2, allow_nan=False)
        handle.write('\n')
    print(json.dumps({'passed_audit': True, 'primary_residuals': 24, 'form_verdicts': 8}))


if __name__ == '__main__':
    main()
