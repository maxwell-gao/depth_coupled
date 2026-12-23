"""Token-ID stream utilities."""
from pathlib import Path
import json
import numpy as np
import torch


class TokenStream:
    def __init__(self, path, context, seed=0):
        self.arr = np.memmap(Path(path), dtype=np.uint32, mode='r')
        self.context = context
        if len(self.arr) < context + 2:
            raise ValueError('Token file is too short.')
        self.rng = np.random.default_rng(seed)
        index = Path(path).with_suffix('.documents.json')
        self.documents = json.loads(index.read_text()) if index.exists() else None
        if self.documents is not None:
            end = 0
            for doc in self.documents:
                if doc['start'] != end or doc['length'] <= 0:
                    raise ValueError('Invalid document offsets.')
                end += doc['length']
            if end != len(self.arr):
                raise ValueError('Document index does not match token file.')
            self.eligible = [i for i, d in enumerate(self.documents) if d['length'] >= context+1]
            self.window_counts = np.array([self.documents[i]['length']-context for i in self.eligible])
            if not self.eligible:
                raise ValueError('No document contains a complete context.')
        self.last_document_ids = None

    def batch(self, batch_size, device):
        if self.documents is None:
            ix = self.rng.integers(0, len(self.arr) - self.context, size=batch_size)
        else:
            ids = self.rng.choice(self.eligible, size=batch_size, p=self.window_counts/self.window_counts.sum())
            self.last_document_ids = ids.tolist()
            ix = [self.documents[i]['start'] + self.rng.integers(self.documents[i]['length']-self.context) for i in ids]
        seq = np.stack([self.arr[i:i+self.context+1] for i in ix]).astype(np.int64)
        seq = torch.from_numpy(seq).to(device=device, non_blocking=True)
        return seq[:, :-1], seq[:, 1:]

    def document_batch(self, document_id, windows, device):
        """Sample windows within one known article for clustered estimates."""
        if self.documents is None or document_id not in self.eligible:
            raise ValueError('A valid document index is required.')
        doc = self.documents[document_id]
        starts = self.rng.integers(0, doc['length']-self.context, size=windows)
        seq = np.stack([self.arr[doc['start']+i:doc['start']+i+self.context+1] for i in starts]).astype(np.int64)
        seq = torch.from_numpy(seq).to(device)
        return seq[:, :-1], seq[:, 1:]
