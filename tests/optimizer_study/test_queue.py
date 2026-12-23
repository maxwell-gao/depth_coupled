"""Check bounded batches and exact manifests before primary probes."""
import json
import runpy
import pytest


def test_batches_preserve_every_identity_and_gpu_limit(tmp_path):
    module=runpy.run_path('scripts/optimizer_study/measurements/queue.py',run_name='test_queue_module')
    jobs=json.loads(open('results/optimizer_study/geometry_projection.json').read())['jobs']
    groups=module['batches'](jobs)
    assert len(groups)==18
    flattened=[j for group in groups for j in group['jobs']]
    identity=lambda j:(j['role'],j['depth'],j['seed'],j['step'])
    assert sorted(map(identity,flattened))==sorted(map(identity,jobs))
    assert all(1<=g['gpus']<=4 and len({(j['role'],j['depth']) for j in g['jobs']})==1 for g in groups)
    assert sum((g['limit_seconds']+10)*g['gpus']/3600 for g in groups)<70
    path=tmp_path/'manifest.json';module['exact_write'](path,[1]);module['exact_write'](path,[1])
    with pytest.raises(ValueError,match='differs'):module['exact_write'](path,[2])
