"""Check complete branch records with small controlled CPU inputs."""
import copy

import torch

from depthresearch.model import TinyLM
from depthresearch.optimizer_study.optim import MatchedOptimizer
from depthresearch.optimizer_study.utility import branches


def test_short_branches_keep_tokens_states_and_full_cost(tmp_path, monkeypatch):
    class Stream:
        def __init__(self, path, context, seed):
            self.generator = torch.Generator().manual_seed(seed)

        def batch(self, batch, device):
            return (torch.randint(16, (batch, 128), generator=self.generator),
                    torch.randint(16, (batch, 128), generator=self.generator))

    monkeypatch.setattr(branches, 'TokenStream', Stream)
    x = torch.arange(256).reshape(2, 128) % 16
    monkeypatch.setattr(branches, 'article_batch', lambda d, device: (x, x.roll(1, 1)))
    torch.manual_seed(603)
    base = TinyLM(vocab=16, width=8, heads=2, layers=2, context=128)
    config = {**base.cfg, 'optimizer': {'family': 'adamw', 'lr': .001, 'weight_decay': 0}}
    results = []
    for label, coefficients, prep in [('native', None, 0.), ('scaled', [.5, 2.], 2.)]:
        model = copy.deepcopy(base)
        optimizer = MatchedOptimizer(model, **config['optimizer'])
        result = branches.run_branch(model, optimizer, {'config': config, 'step': 20480},
                                     [{'sha256': 'controlled_test_article'}], 7991, coefficients,
                                     prep, .1, tmp_path / f'{label}.pt', steps=2)
        assert result['numerical_pass'] and result['steps'] == 2
        assert [p['step'] for p in result['points']] == [0, 2]
        assert result['points'][0]['gpu_seconds'] >= prep + .1
        assert result['points'][1]['gpu_seconds'] > result['points'][0]['gpu_seconds']
        assert result['state_sha256'] == branches.digest(tmp_path / f'{label}.pt')
        saved = torch.load(tmp_path / f'{label}.pt', weights_only=False)
        assert saved['source_step'] == 20480 and branches.finite(saved)
        assert all(float(v['step']) == 2 for v in saved['optimizer']['adam']['state'].values())
        assert len(result['norm_checks']) == (0 if coefficients is None else 2)
        results.append(result)
    assert results[0]['training_batch_sha256'] == results[1]['training_batch_sha256']
    assert results[0]['points'][0]['articles'] == results[1]['points'][0]['articles']
