"""Use frozen spectral predictors without fitting on utility observations."""
import hashlib
import time

import numpy as np
import torch

from depthresearch.data import TokenStream
from depthresearch.diagnostics import sampled_fisher_trace, weight_spectra
from depthresearch.optimizer_study.geometry import readout_errors
from depthresearch.optimizer_study.predict import features
from depthresearch.optimizer_study.selection import decode
from depthresearch.probes import adamw_directions

from .allocation import diagonal_coefficients


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def same_state(actual, expected):
    if torch.is_tensor(actual):
        return torch.is_tensor(expected) and torch.equal(actual.detach().cpu(), expected.detach().cpu())
    if isinstance(actual, dict):
        return isinstance(expected, dict) and actual.keys() == expected.keys() and all(
            same_state(actual[k], expected[k]) for k in actual)
    if isinstance(actual, (tuple, list)):
        return isinstance(expected, (tuple, list)) and len(actual) == len(expected) and all(
            same_state(a, b) for a, b in zip(actual, expected))
    return actual == expected


def article_batch(document, device):
    stream = TokenStream(f"data/wikitext103/{document['split']}.bin", 128)
    actual = stream.documents[document['id']]
    if actual['sha256'] != document['sha256'] or actual['start'] != document['start']:
        raise ValueError('The article identity changed.')
    if len(document['windows']) != 2 or any(s < 0 or s >= actual['length'] - 128 for s in document['windows']):
        raise ValueError('Two fixed windows within the article are required.')
    seq = np.stack([stream.arr[document['start'] + s:document['start'] + s + 129]
                    for s in document['windows']]).astype(np.int64)
    values = torch.from_numpy(seq).to(device)
    return values[:, :-1], values[:, 1:]


def prepare(model, optimizer, checkpoint, checkpoint_sha256, selection, documents, direction_seed):
    """Measure each cost once. Charge it in full to each relevant branch."""
    config = checkpoint['config']
    if config['optimizer']['family'] != 'muon' or config['seed'] not in (11, 22, 33):
        raise ValueError('The frozen held-seed Muon predictor is required.')
    if not documents or any(d['split'] != 'calibration' for d in documents):
        raise ValueError('Only fixed calibration articles may supply allocation features.')
    depth = config['layers']
    device = next(model.parameters()).device
    sync()
    started = time.perf_counter()
    x, y = TokenStream('data/wikitext103/train.bin', 128, direction_seed).batch(2, device)
    _, controls = adamw_directions(model, optimizer, x, y)
    controls['weight_spectra'] = weight_spectra(model)
    controls['sampled_fisher_trace_draws'] = sampled_fisher_trace(model, x, draws=4, seed=direction_seed + 2)
    controls['training_batch_sha256'] = hashlib.sha256(x.cpu().numpy().tobytes() + y.cpu().numpy().tobytes()).hexdigest()
    sync()
    controls_seconds = time.perf_counter() - started
    fit = selection['h1'][f'natural_native:1:{config["seed"]}']
    if fit['selected'] != 'controls_vector':
        raise ValueError('The independently confirmed fixed predictor changed.')
    probe = {'depth': depth, 'step': checkpoint['step'],
             'controls': [None, {str(direction_seed): controls}],
             'checkpoints': [None, {'sha256': checkpoint_sha256}]}
    dummy = {'readout_nll': [0.] * depth, 'readout_covariance': np.zeros((depth, depth)).tolist()}
    record = {'readouts': [None, dummy], 'direction_seed': direction_seed, 'document': documents[0]}
    started = time.perf_counter()
    control_matrix = decode(fit['models']['controls']).predict(features(probe, record, 1, 'controls'), depth)
    controls_prediction_seconds = time.perf_counter() - started
    # Conversion from fp32 to fp64 and back preserves all original parameter values.
    sync()
    started = time.perf_counter()
    original_dtype = next(model.parameters()).dtype
    candidate = decode(fit['models']['controls_vector'])
    matrices = []
    try:
        model.double()
        for document in documents:
            x, y = article_batch(document, device)
            stats, _ = readout_errors(model, x, y)
            record = {'readouts': [None, stats], 'direction_seed': direction_seed, 'document': document}
            matrices.append(candidate.predict(features(probe, record, 1, 'controls_vector'), depth))
    finally:
        model.to(dtype=original_dtype)
    if not same_state(model.state_dict(), checkpoint['model']) or not same_state(optimizer.state_dict(), checkpoint['optimizer']):
        raise ValueError('Feature preparation changed the source weights or optimizer state.')
    sync()
    readout_prediction_seconds = time.perf_counter() - started
    candidate_matrix = np.mean(matrices, axis=0)
    return {'candidate': diagonal_coefficients(candidate_matrix).tolist(),
            'controls': diagonal_coefficients(control_matrix).tolist(),
            'candidate_matrix': candidate_matrix.tolist(), 'controls_matrix': control_matrix.tolist(),
            'cost_seconds': {'candidate': controls_seconds + readout_prediction_seconds,
                             'controls': controls_seconds + controls_prediction_seconds},
            'components_seconds': {'controls': controls_seconds, 'controls_prediction': controls_prediction_seconds,
                                   'readout_and_candidate_prediction': readout_prediction_seconds},
            'direction_training_batch_sha256': controls['training_batch_sha256'],
            'article_sha256': [d['sha256'] for d in documents],
            'source_weights_and_optimizer_restored': True,
            'cost_scope': 'Synchronized control measurements and predictions. No work is amortized across different methods. Run startup, training and evaluation are charged separately.'}
