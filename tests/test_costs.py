from depthresearch.costs import forward_cost, training_cost, probe_cost


def test_cost_terms_and_replica_optimizer():
    cfg = dict(layers=8, width=256, context=128, vocab=8192, heads=4, batch=16)
    forward = forward_cost(cfg)
    assert forward['matmul_per_token'] == 17825792
    a = training_cost(cfg, 1000, 10, 1, 0)
    b = training_cost(cfg, 1000, 10, 4, 0)
    assert b['total_estimated'] == 4*a['total_estimated']
    assert a['adamw_approximation'] == 150000
    probe = probe_cost(cfg, 1000, 2, 16)
    assert probe['total_estimated'] == sum(v for k, v in probe.items() if k != 'total_estimated')
    assert probe['finite_differences'] > probe['readouts'] > 0
