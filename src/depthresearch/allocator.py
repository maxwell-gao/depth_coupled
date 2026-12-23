"""Pilot layer-step controller. The default uses diagonal scores only."""
import torch


class LayerScale:
    def __init__(self, groups, mode='constant', beta=0.9, floor=0.5, cap=1.5):
        if mode not in {'constant','diagonal','adaptive'}:
            raise ValueError(mode)
        self.groups = groups
        self.mode = mode
        self.beta = beta
        self.floor = floor
        self.cap = cap
        self.ema = torch.ones(len(groups), dtype=torch.float64)

    def factors(self):
        if self.mode == 'constant': return [1.]*len(self.groups)
        # Diagonal norm scaling is a negative control. Adaptive accepts probe scores.
        scores = self.ema.clamp_min(1e-10).rsqrt()
        scores /= scores.mean()
        return scores.clamp(self.floor,self.cap).tolist()

    def update(self, scores):
        if self.mode != 'adaptive': return
        scores = torch.as_tensor(scores, dtype=torch.float64)
        if scores.shape != self.ema.shape: raise ValueError('Score shape does not match groups.')
        self.ema = self.beta*self.ema+(1-self.beta)*scores.clamp_min(1e-10)

    def grad_norm_scores(self):
        out=[]
        for group in self.groups:
            out.append(sum(float(p.grad.detach().float().square().sum()) for p in group if p.grad is not None))
        return out
