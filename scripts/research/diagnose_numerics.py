"""Bounded calibration-only diagnosis. Does not evaluate H1 predictions."""
import argparse
import json
import time
from pathlib import Path
import torch
from torch.func import functional_call, jvp
from torch.nn.attention import sdpa_kernel, SDPBackend
from depthresearch.model import TinyLM, layer_groups
from depthresearch.data import TokenStream
from depthresearch.probes import adamw_directions, fisher_gram

p = argparse.ArgumentParser()
p.add_argument('--out', required=True)
a = p.parse_args()
start = time.perf_counter()
torch.cuda.reset_peak_memory_stats()
source = Path('results/h1_probe_fit_d8_s33_k4096_r991')
record = json.loads((source/'probe.json').read_text())
ck = torch.load(record['checkpoint'], map_location='cpu', weights_only=False)
cfg = ck['config']
model = TinyLM(**{k:cfg[k] for k in ('vocab','width','layers','heads','context')}).cuda().eval()
model.load_state_dict(ck['model'])
opt = torch.optim.AdamW([{'params':g} for g in layer_groups(model)], lr=cfg['lr'])
opt.load_state_dict(ck['optimizer'])
train = TokenStream('data/wikitext103/train.bin', cfg['context'], 991)
tx, ty = train.batch(2, 'cuda')
directions, _ = adamw_directions(model, opt, tx, ty)
raw = torch.load(source/'probe.logits.pt', map_location='cpu', weights_only=False)
x = raw[15]['x'].cuda()
names = {id(v):k for k,v in model.named_parameters()}
named_directions = [{names[id(v)]:d for v,d in zip(g,ds)} for g,ds in zip(layer_groups(model),directions)]

@torch.no_grad()
def differences(scales):
    weights = {k:v.detach().clone() for k,v in model.named_parameters()}
    prob = model(x).softmax(-1)
    grams = []
    for h in scales:
        responses = []
        for ds in named_directions:
            plus = functional_call(model, {k:w+h*ds[k].to(w) if k in ds else w for k,w in weights.items()}, (x,))
            minus = functional_call(model, {k:w-h*ds[k].to(w) if k in ds else w for k,w in weights.items()}, (x,))
            responses.append((plus-minus)/(2*h))
        grams.append(fisher_gram(torch.stack(responses,-1),prob).cpu())
    return grams

original32 = differences([.25,.5,1.])
model.double()
original64 = differences([.25,.5,1.])
small64 = differences([.001,.002,.004])
# Use differentiable attention for an independent derivative reference.
torch.backends.mha.set_fastpath_enabled(False)
weights = {k:v.detach() for k,v in model.named_parameters()}
responses = []
with sdpa_kernel(SDPBackend.MATH):
    for ds in named_directions:
        def f(t):
            return functional_call(model,{k:w+t*ds[k].to(w) if k in ds else w for k,w in weights.items()},(x,))
        _, response = jvp(f,(torch.zeros((),device='cuda',dtype=torch.float64),),(torch.ones((),device='cuda',dtype=torch.float64),))
        responses.append(response.detach())
    with torch.no_grad():
        reference = fisher_gram(torch.stack(responses,-1),model(x).softmax(-1)).cpu()

def compare(grams):
    return {'relative_to_jvp':[float((g-reference).norm()/reference.norm()) for g in grams],
            'relative_block_to_jvp':[float((g[1:,1:]-reference[1:,1:]).norm()/reference[1:,1:].norm()) for g in grams],
            'relative_to_middle':[float((g-grams[1]).norm()/grams[1].norm()) for g in grams]}
torch.cuda.synchronize()
result = {'source':str(source),'record_index':15,'document_id':record['records'][15]['document_id'],
          'original_fp32':compare(original32),'original_fp64':compare(original64),'small_fp64':compare(small64),
          'small_scales':[.001,.002,.004],'reference':'fp64 forward-mode JVP; math attention',
          'wall_seconds':time.perf_counter()-start,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),
          'scope':'Numerical diagnosis on calibration only. Not an H1 prediction test.'}
out=Path(a.out);out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(result,indent=2))
print(json.dumps(result),flush=True)
