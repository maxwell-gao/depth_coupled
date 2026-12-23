"""Measure short continuation branches with complete incremental time."""
import contextlib
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch

from depthresearch.costs import forward_cost
from depthresearch.data import TokenStream
from depthresearch.model import nll
from depthresearch.optimizer_study.analysis_io import digest
from depthresearch.optimizer_study.optim import optimizer_flops
from .preparation import article_batch, sync
from .steps import update


def finite(value):
    if torch.is_tensor(value):
        return bool(torch.isfinite(value).all())
    if isinstance(value, dict):
        return all(finite(v) for v in value.values())
    if isinstance(value, (tuple, list)):
        return all(finite(v) for v in value)
    return not isinstance(value, float) or math.isfinite(value)


@torch.no_grad()
def evaluate(model, documents):
    model.eval()
    device = next(model.parameters()).device
    rows = []
    for document in documents:
        x, y = article_batch(document, device)
        context = (torch.autocast('cuda', dtype=torch.bfloat16)
                   if device.type == 'cuda' else contextlib.nullcontext())
        with context:
            loss = float(nll(model(x), y))
        if not math.isfinite(loss):
            raise ValueError('The local evaluation loss is not finite.')
        rows.append({'document_sha256': document['sha256'], 'nll': loss,
                     'token_batch_sha256': hashlib.sha256(x.cpu().numpy().tobytes() + y.cpu().numpy().tobytes()).hexdigest()})
    return rows


def run_branch(model, optimizer, checkpoint, documents, stream_seed, coefficients,
               preparation_seconds, loading_seconds, output_state, steps=64):
    if steps not in (2, 64) or not documents:
        raise ValueError('Use the fixed numerical pilot or complete short horizon.')
    if min(preparation_seconds, loading_seconds) < 0:
        raise ValueError('Measured preparation and loading times must be nonnegative.')
    path = Path(output_state)
    if path.exists():
        raise FileExistsError(path)
    device = next(model.parameters()).device
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats()
    config = checkpoint['config']
    if config['context'] != 128:
        raise ValueError('The original context length is required.')
    stream = TokenStream('data/wikitext103/train.bin', 128, stream_seed)
    forward = sum(forward_cost(config).values())
    opt_flops = optimizer_flops(model, optimizer)
    evaluation_tokens = 0
    sync()
    started = time.perf_counter()
    prefix = preparation_seconds + loading_seconds
    train_seconds = evaluation_seconds = 0.
    points, hashes, norm_checks = [], [], []
    training_flops = 0

    def observe(step):
        nonlocal evaluation_seconds, evaluation_tokens
        sync()
        before = time.perf_counter()
        articles = evaluate(model, documents)
        sync()
        evaluation_seconds += time.perf_counter() - before
        evaluation_tokens += len(documents) * 256
        points.append({'step': step, 'tokens': step * 8192,
                       'gpu_seconds': prefix + time.perf_counter() - started,
                       'train_seconds': train_seconds, 'evaluation_seconds': evaluation_seconds,
                       'nll': float(np.mean([r['nll'] for r in articles])), 'articles': articles,
                       'estimated_training_flops': training_flops,
                       'estimated_evaluation_flops': forward * evaluation_tokens})

    observe(0)
    for step in range(1, steps + 1):
        sync()
        before = time.perf_counter()
        x, y = stream.batch(64, device)
        hashes.append(hashlib.sha256(x.cpu().numpy().tobytes() + y.cpu().numpy().tobytes()).hexdigest())
        loss, check = update(model, optimizer, x, y, coefficients)
        sync()
        train_seconds += time.perf_counter() - before
        training_flops += 3 * forward * 8192 + opt_flops
        if check is not None:
            norm_checks.append({'step': step, **check})
        if step in (16, steps):
            observe(step)
    state = {'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
             'source_step': checkpoint['step'], 'steps': steps, 'config': config,
             'coefficients': coefficients, 'training_batch_sha256': hashes,
             'rng_cpu': torch.get_rng_state(),
             'rng_cuda': torch.cuda.get_rng_state_all() if device.type == 'cuda' else []}
    if not finite(state):
        raise ValueError('The completed local state is not finite.')
    torch.save(state, path)
    state_digest = digest(path)
    sync()
    # The last cost includes the full state audit, checkpoint and its byte hash.
    points[-1]['gpu_seconds'] = prefix + time.perf_counter() - started
    return {'numerical_pass': True, 'source_step': checkpoint['step'], 'steps': steps,
            'points': points, 'training_batch_sha256': hashes, 'norm_checks': norm_checks,
            'preparation_seconds': preparation_seconds, 'loading_seconds': loading_seconds,
            'state_sha256': state_digest, 'state_path': str(path),
            'peak_allocated_gpu_bytes': torch.cuda.max_memory_allocated() if device.type == 'cuda' else None,
            'optimizer_state_bytes': optimizer.state_bytes(),
            'cost_scope': 'One GPU. All measured preparation, loading, token hashing, numerical checks, training, evaluation and final state storage are charged. Approximate FLOPs cover training and evaluation only; feature and scaling arithmetic is unestimated and charged in time. No time extrapolation.'}
