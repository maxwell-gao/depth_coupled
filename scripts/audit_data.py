"""Check token files, article identities, and split separation."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

p = argparse.ArgumentParser()
p.add_argument('--root', default='data/wikitext103')
a = p.parse_args()
root = Path(a.root)
manifest = json.loads((root/'manifest.json').read_text())
assert hashlib.sha256((root/'tokenizer.json').read_bytes()).hexdigest() == manifest['tokenizer_sha256']
assert Tokenizer.from_file(str(root/'tokenizer.json')).get_vocab_size() == manifest['vocab_size']
seen_hashes, seen_titles = set(), set()
summary = {}
for split, expected in manifest['splits'].items():
    path = root/f'{split}.bin'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected['sha256']
    tokens = np.memmap(path, mode='r', dtype=np.uint32)
    assert len(tokens) == expected['tokens'] and tokens.max() < manifest['vocab_size']
    docs = json.loads((root/f'{split}.documents.json').read_text())
    assert len(docs) == expected['documents']
    end = 0
    for doc in docs:
        assert doc['start'] == end and doc['length'] > 0
        end += doc['length']
        assert doc['sha256'] not in seen_hashes and doc['title'] not in seen_titles
        seen_hashes.add(doc['sha256']); seen_titles.add(doc['title'])
    assert end == len(tokens)
    summary[split] = dict(tokens=len(tokens), documents=len(docs))
result = {'status': 'pass', 'splits': summary, 'vocab_size': manifest['vocab_size'],
          'manifest_sha256': hashlib.sha256((root/'manifest.json').read_bytes()).hexdigest(),
          'scope': 'Exact content and normalized title separation. Does not prove absence of paraphrases or shared passages.'}
(root/'audit.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result), flush=True)
