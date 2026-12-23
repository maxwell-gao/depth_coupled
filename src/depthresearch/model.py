"""Small causal Transformer with layer readout hooks."""
import math
import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, width, heads, dropout=0.):
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.mlp = nn.Sequential(nn.Linear(width, 4*width), nn.GELU(), nn.Linear(4*width, width))

    def forward(self, x, mask):
        h = self.norm1(x)
        x = x + self.attn(h, h, h, attn_mask=mask, need_weights=False, is_causal=False)[0]
        return x + self.mlp(self.norm2(x))


class TinyLM(nn.Module):
    def __init__(self, vocab=1024, width=256, layers=8, heads=4, context=128):
        super().__init__()
        self.cfg = dict(vocab=vocab, width=width, layers=layers, heads=heads, context=context)
        self.tok = nn.Embedding(vocab, width)
        self.pos = nn.Embedding(context, width)
        self.blocks = nn.ModuleList([Block(width, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, vocab, bias=False)
        self.head.weight = self.tok.weight
        # Small initial logits for language-model pretraining.
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, mean=0., std=0.02)
                if isinstance(module, nn.Linear) and module.bias is not None:
                    nn.init.zeros_(module.bias)
            if isinstance(module, nn.MultiheadAttention):
                nn.init.normal_(module.in_proj_weight, mean=0., std=0.02)
                nn.init.zeros_(module.in_proj_bias)

    def forward(self, idx, readouts=False):
        b, t = idx.shape
        if t > self.cfg['context']:
            raise ValueError('Input exceeds context length.')
        x = self.tok(idx) + self.pos(torch.arange(t, device=idx.device))[None]
        mask = torch.ones(t, t, dtype=torch.bool, device=idx.device).triu(1)
        intermediates = []
        for block in self.blocks:
            x = block(x, mask)
            if readouts:
                intermediates.append(self.head(self.norm(x)))
        logits = self.head(self.norm(x))
        return (logits, intermediates) if readouts else logits


def nll(logits, target):
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))


def layer_groups(model):
    # The token and output matrix share weights. Keep them in one group.
    return [list(model.tok.parameters()) + list(model.pos.parameters()) + list(model.norm.parameters())] + [list(b.parameters()) for b in model.blocks]
