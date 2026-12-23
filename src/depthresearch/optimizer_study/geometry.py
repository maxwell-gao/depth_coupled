"""Full-group directional probes for matched optimizer-trained models."""
import hashlib
import torch
from depthresearch.model import TinyLM,layer_groups,nll
from depthresearch.probes import adamw_directions,fisher_gram
from depthresearch.optimizer_study.optim import MatchedOptimizer


def load_checkpoint(path,device='cuda'):
    ck=torch.load(path,map_location='cpu',weights_only=False);cfg=ck['config']
    model=TinyLM(**{k:cfg[k] for k in ('vocab','width','layers','heads','context')}).to(device).eval();model.load_state_dict(ck['model'])
    optimizer=MatchedOptimizer(model,**cfg['optimizer']);optimizer.load_state_dict(ck['optimizer'])
    return model,optimizer,ck


def direction_pack(model,optimizer,x,y,random_seeds=(17123,18123)):
    native,diagnostics=adamw_directions(model,optimizer,x,y)
    model.zero_grad(set_to_none=True);nll(model(x),y).backward()
    negative_gradient=[[-p.grad.detach().clone() for p in group] for group in layer_groups(model)];model.zero_grad(set_to_none=True)
    raw={'native':native,'gradient':negative_gradient}
    for index,seed in enumerate(random_seeds):
        generator=torch.Generator(device=x.device).manual_seed(seed)
        raw[f'random{index}']=[[torch.randn(p.shape,device=p.device,dtype=p.dtype,generator=generator) for p in group] for group in layer_groups(model)]
    normalized={};metadata={}
    for family,groups in raw.items():
        norms=[float(sum(d.double().square().sum() for d in ds).sqrt()) for ds in groups]
        if min(norms)<=0:raise ValueError('Zero direction norm.')
        normalized[family]=[[d.double()*(.1/norm) for d in ds] for ds,norm in zip(groups,norms)]
        h=hashlib.sha256()
        for ds in normalized[family]:
            for d in ds:h.update(d.cpu().numpy().tobytes())
        metadata[family]={'natural_norms':norms,'normalized_sha256':h.hexdigest()}
    return normalized,metadata,diagnostics


@torch.no_grad()
def readout_errors(model,x,y):
    final,readouts=model(x,readouts=True);logits=torch.stack(readouts,-1);prob=logits.softmax(-2);length=len(readouts)
    errors=-logits.log_softmax(-2).gather(-2,y[...,None,None].expand(*y.shape,1,length)).squeeze(-2).reshape(-1,length)
    centered=errors-errors.mean(0);cov=centered.T@centered/(len(errors)-1)
    pe=prob.clone();pe.scatter_add_(-2,y[...,None,None].expand(*y.shape,1,length),-torch.ones((*y.shape,1,length),device=y.device,dtype=pe.dtype))
    flat=pe.reshape(-1,length);second=flat.T@flat/y.numel();mean=pe.reshape(-1,pe.shape[-2],length).mean(0);vector_cov=second-mean.T@mean
    return {'readout_covariance':cov.cpu().tolist(),'readout_nll':errors.mean(0).cpu().tolist(),'vector_second_moment':second.cpu().tolist(),'vector_covariance':vector_cov.cpu().tolist(),'final_nll':float(errors[:,-1].mean())},final.softmax(-1)


@torch.no_grad()
def probe_geometry(model,x,directions,common_prob,scales=(.001,.002,.004)):
    groups=layer_groups(model)
    if len(groups)!=len(directions):raise ValueError('Direction groups differ.')
    weights=[[p.clone() for p in group] for group in groups];local_prob=model(x).softmax(-1);local=[];common=[];samples=None
    try:
        for h in scales:
            responses=[]
            for group,original,delta in zip(groups,weights,directions):
                for p,w,d in zip(group,original,delta):p.copy_(w+h*d.to(w))
                plus=model(x)
                for p,w,d in zip(group,original,delta):p.copy_(w-h*d.to(w))
                minus=model(x)
                for p,w in zip(group,original):p.copy_(w)
                responses.append((plus-minus)/(2*h))
            response=torch.stack(responses,-1);local.append(fisher_gram(response,local_prob).cpu());common.append(fisher_gram(response,common_prob).cpu())
            if h==scales[1]:samples=response[:,::16,:32,:].cpu()
    finally:
        for group,original in zip(groups,weights):
            for p,w in zip(group,original):p.copy_(w)
    difference=max(float((g[slice_,slice_]-values[1][slice_,slice_]).norm()/values[1][slice_,slice_].norm().clamp_min(1e-30)) for values in (local,common) for g in values for slice_ in (slice(None),slice(1,None)))
    return {'native_metric_grams':torch.stack(local).tolist(),'common_metric_grams':torch.stack(common).tolist(),'max_relative_difference':difference,'scales':list(scales)},samples
