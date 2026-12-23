"""Run the frozen seed/depth/checkpoint H1 analysis after all probes exist."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from depthresearch.h1 import METHODS, MatrixRidge, normalize_gram, pair_features, spectral_errors, paired_interval

p = argparse.ArgumentParser()
p.add_argument('--manifest', required=True, help='JSON list of probe paths with role fit or test.')
p.add_argument('--out', required=True)
p.add_argument('--data-manifest', default='data/wikitext103/manifest.json')
p.add_argument('--numerics-plan', help='Documented numerical amendment, fixed before test probes.')
a = p.parse_args()
numerics = json.loads(Path(a.numerics_plan).read_text()) if a.numerics_plan else {'scales': [0.25, 0.5, 1.0]}
output = Path(a.out)
if output.exists():
    raise FileExistsError(output)
manifest = json.loads(Path(a.manifest).read_text())
data_manifest = json.loads(Path(a.data_manifest).read_text())
items, identities = [], set()
for entry in manifest:
    probe = json.loads(Path(entry['path']).read_text())
    role = entry['role']
    if role not in ('fit', 'test'):
        raise ValueError('Unknown role.')
    depth, seed, step = (probe['model_config']['layers'], probe['model_config']['seed'], probe['checkpoint_step'])
    if role == 'fit' and (depth not in (8, 16) or step not in (4096, 8192)):
        raise ValueError('Invalid fit depth or checkpoint.')
    if role == 'test' and (depth not in (8, 16, 24) or step not in (16384, 32768)):
        raise ValueError('Invalid test depth or checkpoint.')
    if seed not in (11, 22, 33) or probe['arguments']['scales'] != numerics['scales']:
        raise ValueError('Unexpected seed or scales.')
    if 'probe_dtype' in numerics and probe['arguments'].get('probe_dtype') != numerics['probe_dtype']:
        raise ValueError('Unexpected measurement precision.')
    identity = (role, depth, seed, step, probe['arguments']['seed'])
    if identity in identities:
        raise ValueError('Duplicate probe identity.')
    identities.add(identity)
    if not probe['numerical_pass'] or any(max(r['relative_gram_difference']+r['relative_block_gram_difference']) >= 0.05 for r in probe['records']):
        raise ValueError('Numerical gate failed. Do not interpret H1.')
    if any(r['document_sha256'] is None for r in probe['records']):
        raise ValueError('Document identities are required.')
    split = 'calibration' if role == 'fit' else 'test'
    if probe['token_sources']['direction']['sha256'] != data_manifest['splits']['train']['sha256'] or probe['token_sources']['measurement']['sha256'] != data_manifest['splits'][split]['sha256']:
        raise ValueError('Wrong data split for probe role.')
    for r in probe['records']:
        for g in r['fisher_grams']:
            g = np.asarray(g)
            if g.shape != (depth+1, depth+1) or not np.isfinite(g).all() or not np.allclose(g, g.T):
                raise ValueError('Invalid Gram matrix.')
            if np.linalg.eigvalsh(g).min() < -1e-8*max(np.trace(g), 1e-30):
                raise ValueError('The Gram matrix is not positive semidefinite.')
    items.append((role, probe))
# Require the complete fixed design; never infer completion from a subset.
expected = set()
for role, depths, steps in [('fit', (8, 16), (4096, 8192)), ('test', (8, 16, 24), (16384, 32768))]:
    for depth in depths:
        for seed in (11, 22, 33):
            for step in steps:
                for direction in (991, 1991):
                    expected.add((role, depth, seed, step, direction))
if identities != expected:
    raise ValueError(f'Incomplete probe design: missing {sorted(expected-identities)}, extra {sorted(identities-expected)}')
fit_docs = {r['document_sha256'] for role, q in items if role == 'fit' for r in q['records']}
test_docs = {r['document_sha256'] for role, q in items if role == 'test' for r in q['records']}
if fit_docs & test_docs:
    raise ValueError('Fit and test documents overlap.')
for role in ('fit', 'test'):
    sets = [{r['document_sha256'] for r in q['records']} for rr, q in items if rr == role]
    if any(s != sets[0] for s in sets) or len(sets[0]) != 16:
        raise ValueError('Exactly sixteen matched documents are required per role.')
    for document in sets[0]:
        hashes = {r['token_batch_sha256'] for rr, q in items if rr == role for r in q['records'] if r['document_sha256'] == document}
        if len(hashes) != 1:
            raise ValueError('Probe windows are not matched across models and directions.')
for direction in (991, 1991):
    hashes = {q['directions']['training_batch_sha256'] for _, q in items if q['arguments']['seed'] == direction}
    if len(hashes) != 1:
        raise ValueError('Candidate update batches are not matched.')
rows, coefficients = [], {}
for held_seed in (11, 22, 33):
    fit_items = [q for role, q in items if role == 'fit' and q['model_config']['seed'] != held_seed]
    models = {}
    for method in METHODS:
        features, targets, weights = [], [], []
        for q in fit_items:
            for r in q['records']:
                length = q['model_config']['layers']
                target = normalize_gram(np.asarray(r['fisher_grams'][1])[1:, 1:])
                features.append(pair_features(q, r, method))
                targets.append(target.reshape(-1))
                weights.append(np.full(length*length, 1/(len(q['records'])*length*length)))
        models[method] = MatrixRidge().fit(features, targets, weights)
    coefficients[str(held_seed)] = {m: {'mean': f.mean.tolist(), 'scale': f.scale.tolist(), 'coefficients': f.coefficients.tolist()} for m, f in models.items()}
    for role, q in items:
        if role != 'test' or q['model_config']['seed'] != held_seed:
            continue
        depth = q['model_config']['layers']
        for r in q['records']:
            full = np.asarray(r['fisher_grams'][1])
            target = normalize_gram(full[1:, 1:])
            scores = {method: spectral_errors(model.predict(pair_features(q, r, method), depth), target) for method, model in models.items()}
            rows.append({'seed': held_seed, 'depth': depth, 'step': q['checkpoint_step'],
                         'direction_seed': q['arguments']['seed'], 'document_sha256': r['document_sha256'],
                         'embedding_trace_share': float(full[0, 0]/np.trace(full)), 'scores': scores})
groups = {}
for step in (16384, 32768):
    selected = [r for r in rows if r['step'] == step]
    intervals = {scope: {m: paired_interval(selected, m, depth=depth) for m in METHODS if m != 'candidate'}
                 for scope, depth in [('pooled', None), ('depth24', 24)]}
    passed = all(v['lower'] > 0 for scope in intervals.values() for v in scope.values())
    breakdown = {str(depth): {method: {metric: float(np.mean([r['scores'][method][metric] for r in selected if r['depth'] == depth]))
                                     for metric in ('primary', 'effective_rank', 'leading_share', 'leading_mode', 'matrix_relative_frobenius')}
                             for method in METHODS} for depth in (8, 16, 24)}
    groups[str(step)] = {'gate_pass': passed, 'paired_intervals': intervals, 'per_depth_metrics': breakdown}
result = {'groups': groups, 'h1_gate_pass': all(g['gate_pass'] for g in groups.values()),
          'numerics_plan': numerics,
          'rows': rows, 'fitted_models': coefficients,
          'analysis_plan_sha256': hashlib.sha256(Path('configs/h1_analysis.json').read_bytes()).hexdigest(),
          'probe_hashes': {e['path']: hashlib.sha256(Path(e['path']).read_bytes()).hexdigest() for e in manifest},
          'limits': ['Only three independent seeds.', 'Scalar readout errors are proxies.', 'A failed gate can mean uncertainty rather than a proven null relation.', 'Primary eigenvector overlap is sensitive to a small leading eigengap. Eigengaps are retained in row scores.']}
output.parent.mkdir(parents=True, exist_ok=True)
output.write_text(json.dumps(result, indent=2))
print(json.dumps({'output': str(output), 'h1_gate_pass': result['h1_gate_pass']}))
