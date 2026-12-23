"""Validate complete role grids before fitting or scoring any predictor."""
import hashlib,json
from pathlib import Path
import numpy as np


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()


def load_grid(manifest_path,roles,check_hashes=True):
    protocol=json.loads(Path('configs/optimizer_study/spectral_protocol.json').read_text())
    documents=json.loads(Path('configs/optimizer_study/documents.json').read_text())
    entries=json.loads(Path(manifest_path).read_text());seen=set();items=[];batch_hashes={};token_hashes={};probe_hashes={}
    if any(entry['role'] not in roles for entry in entries):raise ValueError('Manifest contains a forbidden role.')
    if entries:
        from depthresearch.data import TokenStream
        for ds in (4991,5991):
            x,y=TokenStream('data/wikitext103/train.bin',128,ds).batch(2,'cpu')
            batch_hashes[ds]=hashlib.sha256(x.numpy().tobytes()+y.numpy().tobytes()).hexdigest()
        for role in roles:
            split='test' if role=='final' else 'calibration'
            stream=TokenStream(f'data/wikitext103/{split}.bin',128)
            for doc in documents[role]:
                actual=stream.documents[doc['id']]
                if doc['split']!=split or actual['sha256']!=doc['sha256'] or actual['start']!=doc['start']:raise ValueError('Article index differs from frozen windows.')
                if any(s<0 or s>=actual['length']-128 for s in doc['windows']):raise ValueError('Article window is outside its document.')
                seq=np.stack([stream.arr[doc['start']+s:doc['start']+s+129] for s in doc['windows']]).astype(np.int64)
                token_hashes[role,doc['sha256']]=hashlib.sha256(seq[:,:-1].tobytes()+seq[:,1:].tobytes()).hexdigest()
    for entry in entries:
        path=Path(entry['path']);q=json.loads(path.read_text());role=entry['role']
        identity=(role,q['depth'],q['seed'],q['step'])
        if identity in seen:raise ValueError('Duplicate probe identity.')
        seen.add(identity)
        if q['role']!=role or q['pilot'] or not q['numerical_pass']:raise ValueError('Invalid scientific probe.')
        if q['data_manifest_sha256']!=digest('data/wikitext103/manifest.json'):raise ValueError('Data manifest changed.')
        if len(q['records'])!=32:raise ValueError('Two directions and16 articles are required.')
        for index,family in enumerate(('adamw','muon')):
            ck=q['checkpoints'][index]
            if ck['family']!=family or ck['config']['layers']!=q['depth'] or ck['config']['seed']!=q['seed']:raise ValueError('Checkpoint identity mismatch.')
            run=Path(f"results/optimizer_study/train_{family}_d{q['depth']}_s{q['seed']}")
            expected_path=run/f"model/step_{q['step']}.pt"
            if Path(ck['path']).resolve()!=expected_path.resolve():raise ValueError('Checkpoint is not from the selected fresh training run.')
            audit=json.loads((run/'checkpoint_audit.json').read_text())
            config=json.loads(Path(f"configs/optimizer_study/train_{family}_d{q['depth']}_s{q['seed']}.json").read_text())
            audited={r['step']:r for r in audit['checkpoints']}
            if not audit['passed'] or q['step'] not in audited or audited[q['step']]['sha256']!=ck['sha256'] or config!=ck['config'] or audit['initial_sha256']!=ck['initial_sha256']:raise ValueError('Checkpoint metadata differs from its training audit.')
            if check_hashes and digest(ck['path'])!=ck['sha256']:raise ValueError('Checkpoint hash mismatch.')
            if index and ck['initial_sha256']!=q['checkpoints'][0]['initial_sha256']:raise ValueError('Unmatched initial weights.')
            for ds in (4991,5991):
                h=q['controls'][index][str(ds)]['training_batch_sha256']
                if ds in batch_hashes and batch_hashes[ds]!=h:raise ValueError('Unmatched training direction batch.')
                batch_hashes[ds]=h
        expected_docs={d['sha256']:d for d in documents[role]};record_ids=set()
        for r in q['records']:
            sha=r['document']['sha256'];ds=r['direction_seed'];key=(sha,ds)
            if sha not in expected_docs or r['document']!=expected_docs[sha] or ds not in (4991,5991) or key in record_ids:raise ValueError('Wrong or repeated article/direction.')
            record_ids.add(key);token_key=(role,sha)
            if token_key in token_hashes and token_hashes[token_key]!=r['token_batch_sha256']:raise ValueError('Unmatched article windows.')
            token_hashes[token_key]=r['token_batch_sha256']
            expected_geometry={f'{destination}_{family}_{source}' for destination in (0,1) for family in ('native','gradient','random0','random1') for source in ((0,1) if family in ('native','gradient') else (0,))}
            if set(r['geometry'])!=expected_geometry:raise ValueError('Incomplete direction factorial.')
            for g in r['geometry'].values():
                if g['scales']!=[.001,.002,.004] or not np.isfinite(g['max_relative_difference']) or g['max_relative_difference']>=.05:raise ValueError('Numerical gate failed.')
                actual_difference=0.
                for metric in ('native_metric_grams','common_metric_grams'):
                    arr=np.asarray(g[metric]);n=q['depth']+1
                    if arr.shape!=(3,n,n) or not np.isfinite(arr).all() or not np.allclose(arr,arr.transpose(0,2,1)):raise ValueError('Invalid Gram.')
                    if np.linalg.eigvalsh(arr).min() < -1e-8*max(np.trace(arr,axis1=1,axis2=2).max(),1e-30):raise ValueError('Gram is not PSD.')
                    for index in (slice(None),slice(1,None)):
                        reference=arr[1,index,index]
                        if np.trace(reference)<=0:raise ValueError('Zero-trace Gram.')
                        actual_difference=max(actual_difference,max(np.linalg.norm(value[index,index]-reference)/max(np.linalg.norm(reference),1e-30) for value in arr))
                if actual_difference>=.05 or not np.isclose(actual_difference,g['max_relative_difference'],rtol=1e-6,atol=1e-12):raise ValueError('Stored finite-difference check is inconsistent.')
        items.append(q);probe_hashes[str(path)]=digest(path)
    expected={(role,depth,seed,step) for role in roles for depth in (8,16,24) for seed in (11,22,33) for step in protocol['roles'][role]}
    if seen!=expected:raise ValueError(f'Incomplete grid: missing {sorted(expected-seen)}, extra {sorted(seen-expected)}')
    return items,probe_hashes
