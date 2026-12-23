"""Batched hidden-matrix Muon with separate QKV updates and AdamW auxiliaries."""
from collections import defaultdict
import torch
from depthresearch.model import layer_groups


def orthogonalize(matrix, steps=5, dtype=torch.bfloat16):
    """Apply the reference finite Newton-Schulz polynomial, not an exact polar map."""
    transposed=matrix.shape[-2]>matrix.shape[-1]
    x=matrix.to(dtype)
    if transposed:x=x.mT
    x=x/(x.norm(dim=(-2,-1),keepdim=True)+1e-7)
    for _ in range(steps):
        a=x@x.mT
        polynomial=-4.7750*a+(2.0315*a)@a
        x=3.4445*x+polynomial@x
    return x.mT if transposed else x


class MatrixMuon(torch.optim.Optimizer):
    def __init__(self, groups, lr=.02, momentum=.95, weight_decay=.1):
        super().__init__(groups,dict(lr=lr,momentum=momentum,weight_decay=weight_decay,ns_steps=5))

    @torch.no_grad()
    def step(self, closure=None):
        loss=None
        if closure is not None:
            with torch.enable_grad():loss=closure()
        buckets=defaultdict(list)
        for group in self.param_groups:
            for p,name in zip(group['params'],group['names']):
                if p.grad is None:continue
                state=self.state[p]
                if not state:
                    state['momentum_buffer']=torch.zeros_like(p);state['step']=0
                state['step']+=1;beta=group['momentum'];state['momentum_buffer'].lerp_(p.grad,1-beta)
                update=p.grad.lerp(state['momentum_buffer'],beta)
                split=3 if name.endswith('attn.in_proj_weight') else 1
                for part,(w,g) in enumerate(zip(p.chunk(split,0),update.chunk(split,0))):
                    buckets[(tuple(g.shape),group['ns_steps'])].append((w,g,group,p,part))
                p.mul_(1-group['lr']*group['weight_decay'])
        for (shape,steps),entries in buckets.items():
            updates=orthogonalize(torch.stack([entry[1] for entry in entries]),steps)
            factor=max(1.,shape[-2]/shape[-1])**.5
            for entry,update in zip(entries,updates):
                weight,_,group,_,_=entry
                weight.add_(update.to(weight),alpha=-group['lr']*factor)
        return loss


class MatchedOptimizer:
    """Keep complete states for the active optimizer and its parameter groups."""
    def __init__(self, model, family, lr, aux_lr=None, beta2=.95, momentum=.95, weight_decay=.1):
        self.family=family;self.config=dict(family=family,lr=lr,aux_lr=aux_lr,beta2=beta2,momentum=momentum,weight_decay=weight_decay)
        names={id(p):n for n,p in model.named_parameters()};groups=layer_groups(model);hidden=[];aux=[]
        for index,parameters in enumerate(groups):
            matrices=[p for p in parameters if index>0 and p.ndim==2] if family=='muon' else []
            others=[p for p in parameters if all(p is not q for q in matrices)]
            if matrices:hidden.append(dict(params=matrices,names=[names[id(p)] for p in matrices],layer=index,base_lr=lr))
            if others:aux.append(dict(params=others,names=[names[id(p)] for p in others],layer=index,lr=(aux_lr if family=='muon' else lr),base_lr=(aux_lr if family=='muon' else lr)))
        if family not in ('adamw','muon'):raise ValueError(family)
        if family=='muon' and aux_lr is None:raise ValueError('Muon needs an auxiliary AdamW rate.')
        self.matrix=MatrixMuon(hidden,lr,momentum,weight_decay) if hidden else None
        self.adam=torch.optim.AdamW(aux,lr=lr,betas=(.9,beta2),eps=1e-8,weight_decay=weight_decay)
        self.param_groups=(self.matrix.param_groups if self.matrix else [])+self.adam.param_groups

    def zero_grad(self,set_to_none=True):
        self.adam.zero_grad(set_to_none=set_to_none)
        if self.matrix:self.matrix.zero_grad(set_to_none=set_to_none)

    def step(self):
        if self.matrix:self.matrix.step()
        self.adam.step()

    def set_warmup(self,factor):
        for g in self.param_groups:g['lr']=g['base_lr']*factor

    def state_dict(self):
        return dict(family=self.family,config=self.config,adam=self.adam.state_dict(),matrix=self.matrix.state_dict() if self.matrix else None)

    def load_state_dict(self,state):
        if state['family']!=self.family:raise ValueError('Optimizer family mismatch.')
        self.adam.load_state_dict(state['adam'])
        if self.matrix:self.matrix.load_state_dict(state['matrix'])
        self.param_groups=(self.matrix.param_groups if self.matrix else [])+self.adam.param_groups

    def parameter_settings(self):
        return [dict(names=g['names'],layer=g['layer'],lr=g['base_lr'],weight_decay=g['weight_decay'],algorithm='muon' if 'momentum' in g else 'adamw',shapes=[list(p.shape) for p in g['params']],qkv_policy='split into three matrices') for g in self.param_groups]

    def state_bytes(self):
        total=0
        for opt in (self.matrix,self.adam):
            if opt:
                total+=sum(v.numel()*v.element_size() for state in opt.state.values() for v in state.values() if torch.is_tensor(v))
        return total


def optimizer_flops(model,opt):
    """Estimate replicated optimizer arithmetic per rank and step."""
    total=0
    for group in opt.param_groups:
        for p,name in zip(group['params'],group['names']):
            if 'momentum' not in group:total+=15*p.numel();continue
            split=3 if name.endswith('attn.in_proj_weight') else 1
            rows,cols=p.shape;rows//=split;m,n=sorted((rows,cols))
            total+=split*(5*(4*n*m*m+2*m*m*m)+12*n*m)
    return int(total)
