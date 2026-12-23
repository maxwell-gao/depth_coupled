"""Measure readout covariance and raw AdamW directional Fisher geometry."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import torch
from depthresearch.model import TinyLM, layer_groups
from depthresearch.data import TokenStream
from depthresearch.geometry import readout_error_matrix
from depthresearch.probes import adamw_directions, finite_difference_probe
from depthresearch.diagnostics import weight_spectra, sampled_fisher_trace
from depthresearch.costs import probe_cost

p = argparse.ArgumentParser()
p.add_argument('--checkpoint', required=True)
p.add_argument('--train-tokens', required=True)
p.add_argument('--tokens', required=True)
p.add_argument('--out', required=True)
p.add_argument('--batch', type=int, default=4)
p.add_argument('--batches', type=int, default=4)
p.add_argument('--seed', type=int, default=991)
p.add_argument('--document-seed', type=int, default=325)
p.add_argument('--scales', type=float, nargs='+', default=[0.25, 0.5, 1.0])
p.add_argument('--probe-dtype', choices=['float32', 'float64'], default='float32')
p.add_argument('--save-logits', action='store_true')
p.add_argument('--logit-positions', type=int, default=8, help='Saved audit positions. Matrices always use all positions. Zero saves all.')
a = p.parse_args()
start = time.perf_counter()
ck = torch.load(a.checkpoint, map_location='cpu', weights_only=False)
cfg = ck['config']
device = 'cuda' if torch.cuda.is_available() else 'cpu'
if device == 'cuda':
    torch.cuda.reset_peak_memory_stats()
model = TinyLM(**{k: cfg[k] for k in ['vocab', 'width', 'layers', 'heads', 'context']}).to(device).float()
model.load_state_dict(ck['model'])
model.eval()
opt = torch.optim.AdamW([{'params': g} for g in layer_groups(model)], lr=cfg['lr'])
opt.load_state_dict(ck['optimizer'])
train = TokenStream(a.train_tokens, cfg['context'], a.seed)
evaluation = TokenStream(a.tokens, cfg['context'], a.document_seed)
x, y = train.batch(a.batch, device)
directions, diagnostics = adamw_directions(model, opt, x, y)
diagnostics['training_batch_sha256'] = hashlib.sha256(x.cpu().numpy().tobytes()+y.cpu().numpy().tobytes()).hexdigest()
control_start = time.perf_counter()
diagnostics['weight_spectra'] = weight_spectra(model)
diagnostics['sampled_fisher_trace_draws'] = sampled_fisher_trace(model, x, draws=4, seed=a.seed+2)
if device == 'cuda':
    torch.cuda.synchronize()
control_seconds = time.perf_counter()-control_start
if a.probe_dtype == 'float64':
    # Preserve the actual fp32 AdamW direction; use fp64 for local measurements.
    model.double()
records = []
raw = []
document_ids = None
if evaluation.documents is not None:
    if a.batches > len(evaluation.eligible):
        raise ValueError('Each probe batch must use a different document.')
    document_ids = evaluation.rng.choice(evaluation.eligible, size=a.batches, replace=False).tolist()
for batch in range(a.batches):
    if document_ids is None:
        x, y = evaluation.batch(a.batch, device)
    else:
        x, y = evaluation.document_batch(document_ids[batch], a.batch, device)
    with torch.no_grad():
        logits, readouts = model(x, readouts=True)
        errors = readout_error_matrix(readouts, y)
        covariance = errors.double().T @ errors.double() / (errors.shape[0]-1)
        nlls = torch.stack([torch.nn.functional.cross_entropy(z.flatten(0, 1), y.flatten()) for z in readouts])
    result = finite_difference_probe(model, x, directions, a.scales, a.save_logits, a.logit_positions)
    records.append({'batch': batch, 'document_id': None if document_ids is None else document_ids[batch],
                    'token_batch_sha256': hashlib.sha256(x.cpu().numpy().tobytes()+y.cpu().numpy().tobytes()).hexdigest(),
                    'document_sha256': None if document_ids is None else evaluation.documents[document_ids[batch]]['sha256'],
                    'readout_covariance': covariance.cpu().tolist(),
                    'readout_nll': nlls.cpu().tolist(), 'fisher_grams': result['grams'].tolist(),
                    'relative_block_gram_difference': result['relative_block_gram_difference'],
                    'relative_gram_difference': result['relative_gram_difference']})
    if a.save_logits:
        raw.append({'x': x.cpu(), 'y': y.cpu(), 'base_logits': result['base_logits'],
                    'logit_positions': result['logit_positions'],
                    'perturbed_logits': result['perturbed_logits']})
if device == 'cuda':
    torch.cuda.synchronize()
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
if out.exists():
    raise FileExistsError(out)
output = {'checkpoint': a.checkpoint, 'checkpoint_step': ck['step'], 'model_config': cfg,
          'checkpoint_sha256': hashlib.sha256(Path(a.checkpoint).read_bytes()).hexdigest(),
          'arguments': vars(a), 'directions': diagnostics, 'records': records,
          'control_seconds': control_seconds,
          'parameter_count': sum(p.numel() for p in model.parameters()),
          'estimated_flops': probe_cost(cfg, sum(p.numel() for p in model.parameters()), a.batch, a.batches, len(a.scales)),
          'token_sources': {role: {'path': path, 'sha256': hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                                   'document_index_sha256': hashlib.sha256(Path(path).with_suffix('.documents.json').read_bytes()).hexdigest()
                                   if Path(path).with_suffix('.documents.json').exists() else None}
                            for role, path in [('direction', a.train_tokens), ('measurement', a.tokens)]},
          'wall_seconds': time.perf_counter()-start,
          'timing_scope': 'Probe wall_seconds excludes output serialization. The supervising job ledger includes it and process startup.',
          'peak_gpu_bytes': torch.cuda.max_memory_allocated() if device == 'cuda' else 0,
          'numerical_pass': all(max(r['relative_gram_difference']+r['relative_block_gram_difference']) < 0.05 for r in records),
          'scope': 'Raw CE Fisher Gram for one actual AdamW update per group. Group zero contains embeddings and final normalization. No full Jacobian claim. Document IDs are null for unindexed synthetic streams.'}
out.write_text(json.dumps(output, indent=2))
if raw:
    torch.save(raw, out.with_suffix('.logits.pt'))
print(json.dumps({'out': str(out), 'numerical_pass': output['numerical_pass'], 'wall_seconds': output['wall_seconds']}), flush=True)
