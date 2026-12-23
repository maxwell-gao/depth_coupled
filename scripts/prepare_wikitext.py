"""Prepare article-separated WikiText with a training-only BPE vocabulary."""
import hashlib
import json
from pathlib import Path
import re
import urllib.request
import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

root = Path('data/wikitext103')
root.mkdir(parents=True, exist_ok=True)
plan = json.loads(Path('configs/data_plan.json').read_text())
(root/'plan.json').write_text(json.dumps(plan, indent=2))
if (root/'manifest.json').exists():
    raise FileExistsError('The data is already prepared.')
files = {}
source_hashes = {}
for split, count in [('train', 2), ('validation', 1), ('test', 1)]:
    files[split] = []
    for part in range(count):
        name = f'{split}-{part:05d}-of-{count:05d}.parquet'
        path = root/name
        url = f'https://huggingface.co/datasets/{plan["source"]}/resolve/{plan["revision"]}/{plan["configuration"]}/{name}'
        if not path.exists():
            print('Download', name, flush=True)
            with urllib.request.urlopen(url, timeout=120) as response, open(path.with_suffix('.part'), 'wb') as out:
                size = 0
                while chunk := response.read(1024*1024):
                    size += len(chunk)
                    if size > plan['download_byte_limit']:
                        raise RuntimeError('Download limit exceeded.')
                    out.write(chunk)
            path.with_suffix('.part').rename(path)
        source_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
        files[split].append(path)


def articles(paths):
    lines = []
    title = None
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=4096):
            for line in batch.column(0).to_pylist():
                stripped = line.strip()
                if re.fullmatch(r'= [^=].*[^=] =', stripped):
                    if title is not None:
                        yield title, ''.join(lines)
                    title, lines = stripped[2:-2].strip().casefold(), [line]
                elif title is not None:
                    lines.append(line)
                elif stripped:
                    raise ValueError('Text before the first article header.')
    if title is not None:
        yield title, ''.join(lines)


seen_titles, seen_content = set(), set()
documents = {s: [] for s in ['train', 'calibration', 'validation', 'test']}
removed = []
for split in ['test', 'validation', 'train']:
    for title, text in articles(files[split]):
        digest = hashlib.sha256(' '.join(text.split()).encode()).hexdigest()
        if title in seen_titles or digest in seen_content:
            removed.append({'source_split': split, 'title': title, 'sha256': digest})
            continue
        seen_titles.add(title); seen_content.add(digest)
        dest = 'calibration' if split == 'train' and int(hashlib.sha256(title.encode()).hexdigest(), 16)%20 == 0 else split
        documents[dest].append((title, text, digest))
print('Articles', {k: len(v) for k, v in documents.items()}, flush=True)
tokenizer = Tokenizer(models.BPE())
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()
trainer = trainers.BpeTrainer(vocab_size=8192, special_tokens=['<|endoftext|>'], initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
tokenizer.train_from_iterator((d[1] for d in documents['train'][:2000]), trainer=trainer)
tokenizer.save(str(root/'tokenizer.json'))
manifest = {'source_plan': plan, 'source_hashes': source_hashes, 'removed_duplicates': removed,
            'vocab_size': tokenizer.get_vocab_size(), 'tokenizer_sha256': hashlib.sha256((root/'tokenizer.json').read_bytes()).hexdigest(), 'splits': {}}
for split, docs in documents.items():
    path = root/f'{split}.bin'
    if path.exists():
        raise FileExistsError(path)
    offset = 0
    index = []
    with open(path, 'wb') as out:
        for title, text, digest in docs:
            ids = tokenizer.encode(text).ids + [tokenizer.token_to_id('<|endoftext|>')]
            np.array(ids, dtype=np.uint32).tofile(out)
            index.append({'title': title, 'sha256': digest, 'start': offset, 'length': len(ids)})
            offset += len(ids)
    (root/f'{split}.documents.json').write_text(json.dumps(index))
    manifest['splits'][split] = {'documents': len(index), 'tokens': offset, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()}
    print(split, manifest['splits'][split], flush=True)
(root/'manifest.json').write_text(json.dumps(manifest, indent=2))
