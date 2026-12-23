"""Controlled direction, readout, and residual intervention measurements."""
import hashlib
import numpy as np
import torch
from depthresearch.model import TinyLM, layer_groups, nll
from depthresearch.probes import adamw_directions, fisher_gram


def tensor_hash(tensors):
    h=hashlib.sha256()
    for t in tensors:h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def load_model(path, device='cuda'):
    ck=torch.load(path,map_location='cpu',weights_only=False);cfg=ck['config']
    model=TinyLM(**{k:cfg[k] for k in ('vocab','width','layers','heads','context')}).to(device).eval()
    model.load_state_dict(ck['model'])
    opt=torch.optim.AdamW([{'params':g} for g in layer_groups(model)],lr=cfg['lr']);opt.load_state_dict(ck['optimizer'])
    return model,opt,cfg


def directions(model,opt,x,y,random_seeds=(7123,8123),norm=.1):
    adam,diagnostics=adamw_directions(model,opt,x,y)
    model.zero_grad(set_to_none=True);nll(model(x),y).backward()
    sgd=[[-p.grad.detach().clone() for p in g] for g in layer_groups(model)]
    model.zero_grad(set_to_none=True)
    raw={'adam':adam[1:],'sgd':sgd[1:]}
    for i,seed in enumerate(random_seeds):
        gen=torch.Generator(device=x.device).manual_seed(seed)
        raw[f'random{i}']=[[torch.randn(p.shape,device=p.device,dtype=p.dtype,generator=gen) for p in g] for g in layer_groups(model)[1:]]
    values,meta={},{}
    for name,groups in raw.items():
        norms=[float(sum(d.double().square().sum() for d in ds).sqrt()) for ds in groups]
        assert min(norms)>0
        values[name]=[[d.double()*(norm/n) for d in ds] for ds,n in zip(groups,norms)]
        meta[name]={'norms':norms,'normalized_hash':tensor_hash([d for ds in values[name] for d in ds])}
    return values,meta,diagnostics


@torch.no_grad()
def forward_states(model,x,gates=None):
    h=model.tok(x)+model.pos(torch.arange(x.shape[1],device=x.device))[None]
    mask=torch.ones(x.shape[1],x.shape[1],dtype=torch.bool,device=x.device).triu(1)
    states=[];increments=[]
    for i,block in enumerate(model.blocks):
        delta=block(h,mask)-h
        h=h+(1. if gates is None else gates.get(i,1.))*delta
        states.append(h);increments.append(delta)
    return model.head(model.norm(h)),states,increments


@torch.no_grad()
def readout_stats(model,states,increments,y,final):
    logits=torch.stack([model.head(model.norm(h)) for h in states],-1)
    probs=logits.softmax(-2)
    nlls=-logits.log_softmax(-2).gather(-2,y[...,None,None].expand(*y.shape,1,len(states))).squeeze(-2)
    errors=nlls.reshape(-1,len(states));center=errors-errors.mean(0)
    covariance=center.T@center/(len(center)-1)
    prob_errors=probs.clone();prob_errors.scatter_add_(-2,y[...,None,None].expand(*y.shape,1,len(states)),-torch.ones((*y.shape,1,len(states)),dtype=probs.dtype,device=probs.device))
    flat=prob_errors.reshape(-1,len(states));vector=flat.T@flat/y.numel()
    logit_gram=fisher_gram(logits-final.unsqueeze(-1),final.softmax(-1))
    inc=torch.stack(increments,-1).reshape(-1,len(states));inc_gram=inc.T@inc/y.numel()
    kl=(probs*(logits.log_softmax(-2)-final.log_softmax(-1).unsqueeze(-1))).sum(-2).mean((0,1))
    return {'readout_covariance':covariance.cpu().tolist(),'readout_nll':errors.mean(0).cpu().tolist(),'probability_error_gram':vector.cpu().tolist(),'logit_difference_gram':logit_gram.cpu().tolist(),'residual_increment_gram':inc_gram.cpu().tolist(),'readout_final_kl':kl.cpu().tolist()}


@torch.no_grad()
def residual_comparison(states0,states1):
    out=[]
    for a,b in zip(states0,states1):
        a=a.reshape(-1,a.shape[-1]);b=b.reshape(-1,b.shape[-1]);a=a-a.mean(0);b=b-b.mean(0)
        cka=(a.T@b).square().sum()/((a.T@a).norm()*(b.T@b).norm()).clamp_min(1e-30)
        out.append({'cka_distance':float((1-cka).clamp(0,1)),'relative_distance':float((a-b).norm()/a.norm().clamp_min(1e-30))})
    return out


@torch.no_grad()
def geometry(model,x,directions,reference_prob,scales=(.001,.002,.004)):
    groups=layer_groups(model)[1:];weights=[[p.clone() for p in g] for g in groups]
    prob=model(x).softmax(-1);all_local=[];all_fixed=[];audit=None
    try:
        for h in scales:
            responses=[]
            for group,ws,ds in zip(groups,weights,directions):
                for p,w,d in zip(group,ws,ds):p.copy_(w+h*d)
                plus=model(x)
                for p,w,d in zip(group,ws,ds):p.copy_(w-h*d)
                minus=model(x)
                for p,w in zip(group,ws):p.copy_(w)
                responses.append((plus-minus)/(2*h))
            response=torch.stack(responses,-1)
            all_local.append(fisher_gram(response,prob).cpu());all_fixed.append(fisher_gram(response,reference_prob).cpu())
            if h==scales[len(scales)//2]:audit=response[:,::16,:32,:].cpu()
    finally:
        for g,ws in zip(groups,weights):
            for p,w in zip(g,ws):p.copy_(w)
    agreement=max(float((g-grams[1]).norm()/grams[1].norm().clamp_min(1e-30)) for grams in (all_local,all_fixed) for g in grams)
    return {'local_grams':torch.stack(all_local).tolist(),'fixed_grams':torch.stack(all_fixed).tolist(),'agreement':agreement},audit


@torch.no_grad()
def interactions(model,x,base,fraction=.1):
    length=len(model.blocks);pairs=[(0,1),(length//2-1,length//2),(length-2,length-1),(0,length//2),(0,length-1),(length//2-1,length-1)]
    ids=sorted(set(i for pair in pairs for i in pair));single={i:forward_states(model,x,{i:1-fraction})[0]-base for i in ids}
    prob=base.softmax(-1);out=[]
    for i,j in pairs:
        both=forward_states(model,x,{i:1-fraction,j:1-fraction})[0]-base
        mixed=both-single[i]-single[j]
        vectors=torch.stack([single[i],single[j],mixed],-1)
        gram=fisher_gram(vectors,prob)
        ratio=float(gram[2,2]/(gram[0,0]+gram[1,1]).clamp_min(1e-30))
        out.append({'pair':[i,j],'mixed_energy_ratio':ratio,'gram':gram.cpu().tolist()})
    return out
