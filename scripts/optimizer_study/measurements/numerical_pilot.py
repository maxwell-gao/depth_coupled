"""Compare full-shape finite differences with independent forward-mode JVPs."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import torch
from torch.func import functional_call, jvp
from torch.nn.attention import sdpa_kernel, SDPBackend
from depthresearch.data import TokenStream
from depthresearch.model import layer_groups
from depthresearch.probes import fisher_gram
from depthresearch.optimizer_study.geometry import load_checkpoint, direction_pack
from depthresearch.optimizer_study.analysis_io import digest

p = argparse.ArgumentParser(); p.add_argument('--out', required=True); a = p.parse_args()
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
if (out / 'probe.json').exists() or (out / 'jvp_audit.json').exists():
    raise FileExistsError(out)
paths = [f'results/optimizer_study/dev1_{family}_0_0/model/step_8192.pt' for family in ('adamw', 'muon')]
subprocess.run([sys.executable, 'scripts/optimizer_study/probe_pair.py', '--depth', '8', '--seed', '101',
                '--step', '8192', '--role', 'fit', '--pilot', '--adam-checkpoint', paths[0],
                '--muon-checkpoint', paths[1], '--out', str(out / 'probe.json')], check=True)
probe = json.loads((out / 'probe.json').read_text()); start = time.perf_counter()
models, packs = [], []
for path in paths:
    model, optimizer, checkpoint = load_checkpoint(path)
    x, y = TokenStream('data/wikitext103/train.bin', 128, 4991).batch(2, 'cuda')
    directions, metadata, diagnostics = direction_pack(model, optimizer, x, y)
    models.append(model.double()); packs.append(directions)
    del optimizer, checkpoint
record = probe['records'][0]; doc = record['document']
stream = TokenStream('data/wikitext103/calibration.bin', 128)
seq = torch.from_numpy(np.stack([stream.arr[doc['start'] + s:doc['start'] + s + 129] for s in doc['windows']]).astype(np.int64)).cuda()
x = seq[:, :-1]
with torch.no_grad():
    probabilities = [model(x).softmax(-1) for model in models]
common = (probabilities[0] + probabilities[1]) / 2
torch.backends.mha.set_fastpath_enabled(False)
results = {}; torch.cuda.reset_peak_memory_stats()
for destination, model in enumerate(models):
    names = {id(p): n for n, p in model.named_parameters()}
    weights = {n: p.detach().clone() for n, p in model.named_parameters()}
    for family in ('native', 'gradient', 'random0', 'random1'):
        for source in ((0, 1) if family in ('native', 'gradient') else (0,)):
            key = f'{destination}_{family}_{source}'; responses = []
            for group, delta in zip(layer_groups(model), packs[source][family]):
                tangent = {names[id(p)]: d for p, d in zip(group, delta)}
                def function(t):
                    return functional_call(model, {n: w + t * tangent[n] if n in tangent else w for n, w in weights.items()}, (x,))
                with sdpa_kernel(SDPBackend.MATH):
                    _, response = jvp(function, (torch.zeros((), device='cuda', dtype=torch.double),),
                                      (torch.ones((), device='cuda', dtype=torch.double),))
                responses.append(response.detach())
            response = torch.stack(responses, -1); comparisons = {}
            for metric, probability in (('native_metric_grams', probabilities[destination]), ('common_metric_grams', common)):
                exact = fisher_gram(response, probability)
                finite = torch.tensor(record['geometry'][key][metric][1], device='cuda')
                for label, index in (('full', slice(None)), ('blocks', slice(1, None))):
                    comparisons[f'{metric}:{label}'] = float((finite[index, index] - exact[index, index]).norm() / exact[index, index].norm().clamp_min(1e-30))
            results[key] = comparisons
            print(json.dumps({'key': key, 'max_relative_error': max(comparisons.values())}), flush=True)
            del response, responses
    if not all(torch.equal(weights[n], p) for n, p in model.named_parameters()):
        raise RuntimeError('JVP changed model weights.')
maximum = max(v for row in results.values() for v in row.values())
torch.cuda.synchronize()
audit = {'passed': maximum < .005 and probe['numerical_pass'], 'relative_error_limit': .005,
         'maximum_relative_error': maximum, 'comparisons': results, 'probe_sha256': digest(out / 'probe.json'),
         'jvp_seconds': time.perf_counter() - start, 'peak_jvp_gpu_bytes': torch.cuda.max_memory_allocated(),
         'scope': 'One calibration article, two full128-token windows, all12 direction cells and all9 groups. Independent forward-mode derivatives on real development checkpoints. No spectral selection.'}
(out / 'jvp_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
if not audit['passed']:
    raise RuntimeError('Independent JVP gate failed. Keep outputs and stop primary probes.')
print(json.dumps(audit), flush=True)
