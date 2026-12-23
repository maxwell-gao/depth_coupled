"""Audit final research artifacts without GPU use."""
import hashlib
import json
from pathlib import Path
import zipfile
import numpy as np
import torch
from depthresearch.data import TokenStream


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 << 20), b''):
            h.update(block)
    return h.hexdigest()


def batch_hash(x, y):
    return hashlib.sha256(x.numpy().tobytes()+y.numpy().tobytes()).hexdigest()


freeze = read('configs/analysis_freeze_v2.json')['sha256']
assert all(digest(p) == h for p, h in freeze.items())
with zipfile.ZipFile('results/protocol_v1/frozen_source.zip') as z:
    old = read('configs/analysis_freeze.json')['sha256']
    assert all(hashlib.sha256(z.read(p)).hexdigest() == h for p, h in old.items())
checkpoints = {}
for depth in (8, 16, 24):
    for seed in (11, 22, 33):
        root = Path(f'results/h1_train_d{depth}_s{seed}')
        audit = read(root/'checkpoint_audit.json')
        assert audit['pass'] and read(root/'exit.json')['returncode'] == 0
        for row in audit['checkpoints']:
            path = str(root/f"model/step_{row['step']}.pt")
            assert row['weights_and_adamw_finite'] and digest(path) == row['sha256']
            checkpoints[path] = row['sha256']
assert len(checkpoints) == 36
schedule = read('configs/probe_schedule_v2.json')['selected_documents']
expected = {}
for split in ('calibration', 'test'):
    stream = TokenStream(f'data/wikitext103/{split}.bin', 128)
    expected[split] = []
    for doc in schedule[split]:
        offset = stream.documents[doc['id']]['start']
        seq = torch.from_numpy(np.stack([stream.arr[offset+s:offset+s+129] for s in doc['window_starts_within_document']]).astype(np.int64))
        expected[split].append((doc, batch_hash(seq[:, :-1], seq[:, 1:])))
training_hashes = {s: batch_hash(*TokenStream('data/wikitext103/train.bin', 128, s).batch(2, 'cpu')) for s in (991, 1991)}
manifest = read('configs/probe_manifest_v2.json')
identities = set()
for item in manifest:
    path = Path(item['path'])
    p = read(path)
    assert read(path.parent/'exit.json')['returncode'] == 0 and p['numerical_pass']
    assert checkpoints[p['checkpoint']] == p['checkpoint_sha256']
    a, cfg = p['arguments'], p['model_config']
    split = 'calibration' if item['role'] == 'fit' else 'test'
    assert a['tokens'] == f'data/wikitext103/{split}.bin'
    assert a['scales'] == [.001, .002, .004] and a['probe_dtype'] == 'float64'
    assert p['directions']['training_batch_sha256'] == training_hashes[a['seed']]
    identity = (item['role'], cfg['layers'], cfg['seed'], p['checkpoint_step'], a['seed'])
    assert identity not in identities
    identities.add(identity)
    raw = torch.load(path.with_suffix('.logits.pt'), map_location='cpu', mmap=True, weights_only=False)
    assert len(raw) == len(p['records']) == 16
    for r, saved, (doc, token_hash) in zip(p['records'], raw, expected[split]):
        assert r['document_id'] == doc['id'] and r['document_sha256'] == doc['sha256']
        assert r['token_batch_sha256'] == token_hash == batch_hash(saved['x'], saved['y'])
        assert saved['base_logits'].shape == (2, 8, 8192) and saved['base_logits'].dtype == torch.float64
        assert len(saved['perturbed_logits']) == 3
        for logits in saved['perturbed_logits']:
            assert logits.shape == (cfg['layers']+1, 2, 2, 8, 8192) and logits.dtype == torch.float64
        grams = np.asarray(r['fisher_grams'])
        assert grams.shape == (3, cfg['layers']+1, cfg['layers']+1)
        assert np.isfinite(grams).all() and np.allclose(grams, grams.transpose(0, 2, 1))
        assert np.linalg.eigvalsh(grams).min() > -1e-8
assert len(identities) == 60
assert sum(i[0] == 'fit' for i in identities) == 24
assert all(d in (8, 16) and k in (4096, 8192) for role, d, s, k, r in identities if role == 'fit')
assert all(k in (16384, 32768) for role, d, s, k, r in identities if role == 'test')
assert digest('results/h1_analysis.json') == digest('results/h1_analysis_reproduced.json')
a = read('results/h1_analysis.json')
assert a['groups']['16384']['gate_pass'] and not a['groups']['32768']['gate_pass'] and not a['h1_gate_pass']
assert len(a['rows']) == 576
cost = read('results/cost_report.json')
assert not cost['unfinished_reservations'] and cost['completed_gpu_hours'] < 200
main = [j for j in cost['jobs'] if j['name'].startswith('h1_train_')]
assert len(main) == 9 and all(j['training_tokens'] == 268435456 for j in main)
assert read('data/wikitext103/audit.json')['status'] == 'pass'
counts = {}
for directory in [Path('.'), *[p for base in ('src', 'scripts', 'tests', 'docs', 'configs', 'results') for p in [Path(base), *Path(base).rglob('*')] if p.is_dir() and '__pycache__' not in str(p)]]:
    md, py = len(list(directory.glob('*.md'))), len(list(directory.glob('*.py')))
    assert md <= 5 and py <= 10, str(directory)
    if md or py:
        counts[str(directory)] = {'markdown': md, 'python': py}
for name in ('training_curves', 'h1_prediction_intervals'):
    for ext in ('png', 'pdf'):
        assert (Path('results/figures')/f'{name}.{ext}').stat().st_size > 1000
for name in ('inverse_depth', 'nonlinear_attention', 'heavy_tail', 'sharpness', 'soap', 'internal_policies'):
    assert (Path('references')/f'{name}.txt').stat().st_size > 1000
out = {'passed': True, 'frozen_files_verified': len(freeze), 'original_frozen_files_verified': len(old), 'checkpoint_hashes_verified': len(checkpoints), 'probes_verified': len(identities), 'document_measurements_verified': 960, 'raw_logits_scope': 'All saved shapes and dtypes checked. All token batches checked against frozen document windows. Raw logits are sampled at eight positions. Gram values checked finite and PSD; raw logit values not scanned in this audit.', 'analysis_reproduction_sha256': digest('results/h1_analysis.json'), 'gpu_hours': cost['completed_gpu_hours'], 'directory_counts': counts, 'scientific_outcome': 'Mixed H1: early gate passes; final gate fails. Overall gate fails. H2 is not applicable under the frozen decision rule.', 'requirements': {'theory_and_six_references': 'docs/NOTES.md; references/', 'hypotheses_expected_results_failure_rules': 'configs/h1_analysis.json; configs/probe_schedule_v2.json; results/journal.jsonl', 'pilots_before_main_training': 'results/cost_report.json; results/natural_pilot_001/', 'natural_text_and_split_audit': 'data/wikitext103/audit.json', 'held_out_depth_checkpoint_seed': 'configs/h1_analysis.json; results/h1_analysis.json', 'all_required_predictive_controls': 'results/h1_analysis.json', 'multiple_seeds_and_uncertainty': 'Three seeds; 2000 paired hierarchical bootstrap replicates; results/h1_analysis.json', 'matched_tokens_and_compute': 'results/depth_comparison.json', 'time_memory_flops_sync': 'results/cost_report.json; docs/COMPUTE.md; per-job telemetry and exits. FLOPs are incomplete estimates, not hardware measurements.', 'positive_and_negative_evidence': 'results/summary.md; original nine probes retained; numerical diagnosis retained', 'software_checks': '17 tests passed after amendment, before v2 freeze, recorded in freeze and journal; exact real-analysis reproduction checked here', 'conditional_optimizer_work': 'Not run because the overall H1 gate failed. No claim of useful allocation or compute savings.', 'success_scope': 'Scoped negative checkpoint-transfer result for this predictor. Earlier positive evidence precludes a universal negative claim.', 'documentation_and_layout': 'Existing report and docs use short technical statements and claim labels; src layout; direct file counts checked.'}}
Path('results/completion_audit.json').write_text(json.dumps(out, indent=2)+'\n')
print(json.dumps({k:v for k,v in out.items() if k not in ('directory_counts','requirements')}, indent=2))
