import json
import numpy as np
import torch
import pytest
from depthresearch.data import TokenStream


def test_no_document_crossing(tmp_path):
    path = tmp_path/'tokens.bin'
    np.array([1]*12+[2]*9, dtype=np.uint32).tofile(path)
    index = [{'start': 0, 'length': 12}, {'start': 12, 'length': 9}]
    path.with_suffix('.documents.json').write_text(json.dumps(index))
    stream = TokenStream(path, 8, 0)
    x, y = stream.batch(100, 'cpu')
    assert torch.equal(x, y)
    assert set(stream.last_document_ids) == {0, 1}
    x, y = stream.document_batch(1, 4, 'cpu')
    assert torch.all(x == 2) and torch.all(y == 2)
    index[1]['start'] = 11
    path.with_suffix('.documents.json').write_text(json.dumps(index))
    with pytest.raises(ValueError, match='offsets'):
        TokenStream(path, 8)
