"""Audit utility identities, paired data, saved states and full costs."""
import json
from pathlib import Path

import numpy as np
import torch

from depthresearch.data import TokenStream
from depthresearch.optimizer_study.analysis_io import digest
from .branches import finite
from .preparation import article_batch
from .scoring import charge_overhead


def load_cases(manifest_path, phase):
    entries = json.loads(Path(manifest_path).read_text())
    if phase not in ('pilot', 'development', 'confirmation') or any(e['phase'] != phase for e in entries):
        raise ValueError('A manifest cannot include another utility phase.')
    root = Path('results/optimizer_study')
    config = Path('configs/optimizer_study/utility')
    documents = json.loads((config / 'documents.json').read_text())
    freeze_name = 'pilot_freeze.json' if phase == 'pilot' else 'confirmation_freeze.json'
    freeze = json.loads((config / freeze_name).read_text())
    for source, expected_hash in freeze['sha256'].items():
        if digest(source) != expected_hash:
            raise ValueError(f'Frozen utility input changed: {source}')
    if phase == 'pilot':
        expected = {(8, 22, 20480)}
        adaptation = evaluation = documents['adaptation_calibration'][:2]
        steps = 2
    elif phase == 'development':
        expected = {(d, 11, 20480) for d in (8, 16)}
        adaptation = documents['adaptation_calibration'][:8]
        evaluation = documents['adaptation_calibration'][8:]
        steps = 64
    else:
        expected = {(24, s, t) for s in (11, 22, 33) for t in (20480, 28672)}
        adaptation = documents['adaptation_calibration']
        evaluation = documents['confirmation_test']
        steps = 64
    expected_tokens = {}
    exponents = [-.5, 0., .5] if phase != 'confirmation' else [float(json.loads((root / 'utility_selection.json').read_text())['position_exponent'])]
    expected_methods = {'native_adamw', 'native_muon', 'candidate', 'controls'} | {f'position:{p}' for p in exponents}
    import hashlib
    for doc in evaluation:
        x, y = article_batch(doc, 'cpu')
        expected_tokens[doc['sha256']] = hashlib.sha256(x.numpy().tobytes() + y.numpy().tobytes()).hexdigest()
    seen, cases, hashes = set(), [], {}
    for entry in entries:
        path = Path(entry['path'])
        case = json.loads(path.read_text())
        identity = (case['depth'], case['seed'], case['step'])
        if case['phase'] != phase or identity in seen or identity not in expected or not case['numerical_pass']:
            raise ValueError('Wrong, repeated or invalid utility case.')
        if set(case['methods']) != expected_methods or set(case['order']) != expected_methods or len(case['order']) != len(expected_methods):
            raise ValueError('A required branch is missing, repeated or replaced.')
        seen.add(identity)
        freeze_name = 'pilot_freeze.json' if phase == 'pilot' else 'confirmation_freeze.json'
        if case['freeze_sha256'] != digest(config / freeze_name):
            raise ValueError('Utility source freeze differs.')
        if case['selection_sha256'] != digest(root / 'spectral_selection.json') or case['documents_sha256'] != digest(config / 'documents.json'):
            raise ValueError('Frozen utility predictor or articles changed.')
        if case['allocation']['article_sha256'] != [d['sha256'] for d in adaptation] or not case['allocation']['source_weights_and_optimizer_restored']:
            raise ValueError('Allocation data or source-state restoration differs.')
        source_configs = {}
        for family in ('adamw', 'muon'):
            run = root / f'train_{family}_d{case["depth"]}_s{case["seed"]}'
            source = run / f'model/step_{case["step"]}.pt'
            audit = json.loads((run / 'checkpoint_audit.json').read_text())
            expected_sha = {r['step']: r['sha256'] for r in audit['checkpoints']}[case['step']]
            if not audit['passed'] or case['checkpoint_sha256'][family] != expected_sha or digest(source) != expected_sha:
                raise ValueError('A source training checkpoint differs.')
            source_configs[family] = json.loads(Path(f'configs/optimizer_study/train_{family}_d{case["depth"]}_s{case["seed"]}.json').read_text())
        stream_seed = 7991 if case['step'] == 20480 else 8991
        dx, dy = TokenStream('data/wikitext103/train.bin', 128, stream_seed).batch(2, 'cpu')
        if case['allocation']['direction_training_batch_sha256'] != hashlib.sha256(dx.numpy().tobytes() + dy.numpy().tobytes()).hexdigest():
            raise ValueError('The feature direction batch differs from the fixed batch.')
        stream = TokenStream('data/wikitext103/train.bin', 128, stream_seed)
        training_hashes = []
        for _ in range(steps):
            x, y = stream.batch(64, 'cpu')
            training_hashes.append(hashlib.sha256(x.numpy().tobytes() + y.numpy().tobytes()).hexdigest())
        for method, branch in case['methods'].items():
            if not branch['numerical_pass'] or branch['steps'] != steps or branch['source_step'] != case['step'] or branch['training_batch_sha256'] != training_hashes:
                raise ValueError('A branch state or token stream differs.')
            if [p['step'] for p in branch['points']] != ([0, 2] if steps == 2 else [0, 16, 64]):
                raise ValueError('The utility evaluation cadence differs.')
            for point in branch['points']:
                rows = point['articles']
                tokens = {r['document_sha256']: r['token_batch_sha256'] for r in rows}
                if len(rows) != len(expected_tokens) or tokens != expected_tokens or not finite(point):
                    raise ValueError('An evaluation article, window or finite-value check differs.')
                if point['tokens'] != point['step'] * 8192 or not np.isclose(point['nll'], np.mean([r['nll'] for r in rows])):
                    raise ValueError('Evaluation loss or training-token accounting differs.')
            checks = branch['norm_checks']
            scaled = not method.startswith('native_')
            if len(checks) != (steps if scaled else 0) or any(r['relative_norm_error'] > 5e-5 for r in checks) or not finite(checks):
                raise ValueError('An update norm check failed or is missing.')
            state_path = path.parent / f'{method.replace(":", "_")}.pt'
            if Path(branch['state_path']).resolve() != state_path.resolve() or digest(state_path) != branch['state_sha256']:
                raise ValueError('The stored branch state differs.')
            state = torch.load(state_path, map_location='cpu', weights_only=False)
            family = 'adamw' if method == 'native_adamw' else 'muon'
            if not finite(state) or state['config'] != source_configs[family] or state['steps'] != steps or state['source_step'] != case['step'] or state['training_batch_sha256'] != training_hashes:
                raise ValueError('Saved optimizer or model state is invalid.')
            adam = state['optimizer']['adam']['state']
            if not adam or any(float(v['step']) != case['step'] + steps for v in adam.values()):
                raise ValueError('The auxiliary optimizer state has the wrong step.')
            matrix = state['optimizer']['matrix']
            if family == 'muon':
                if not matrix or not matrix['state'] or any(v['step'] != case['step'] + steps for v in matrix['state'].values()):
                    raise ValueError('The Muon state has the wrong step.')
            elif matrix is not None:
                raise ValueError('The AdamW control has a matrix optimizer.')
            del state
        ended = json.loads((path.parent.parent / 'exit.json').read_text())
        cases.append(charge_overhead(case, ended))
        hashes[str(path)] = digest(path)
    if seen != expected or len(entries) != len(expected):
        raise ValueError('The complete fixed utility grid is required.')
    return cases, hashes
