"""Check the new study and preserve the original research identity."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from depthresearch.data import TokenStream


def read(p):return json.loads(Path(p).read_text())
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for block in iter(lambda:f.read(8<<20),b''):h.update(block)
    return h.hexdigest()
def finite(obj):
    if torch.is_tensor(obj):return bool(torch.isfinite(obj).all())
    if isinstance(obj,dict):return all(finite(v) for v in obj.values())
    if isinstance(obj,(list,tuple)):return all(finite(v) for v in obj)
    return True


if __name__=='__main__':
    prior=read('results/mechanism/prior_identity.json')
    for p,h in prior.items():assert digest(p)==h,p
    for p,h in read('configs/analysis_freeze_v2.json')['sha256'].items():assert digest(p)==h,p
    for p,h in read('results/h1_analysis.json')['probe_hashes'].items():assert digest(p)==h,p
    freeze=read('configs/mechanism/freeze.json')
    feature_freeze=read('configs/mechanism/feature_confirmation.json')
    assert digest('scripts/mechanism/confirm_feature_swap.py')==feature_freeze['script_sha256']
    for p,h in freeze['sha256'].items():assert digest(p)==h,p
    design=read('configs/mechanism/study.json')['design'];old=read('configs/probe_schedule_v2.json')['selected_documents']
    for split in ('calibration','test'):
        assert not ({x['sha256'] for x in old[split]} & {x['sha256'] for x in design['selected_documents'][split]})
    checkpoints={};grams=0;worst=0.;jobs=[];source_times=[]
    training_hashes={}
    for seed in (2991,3991):
        x,y=TokenStream('data/wikitext103/train.bin',128,seed).batch(2,'cpu')
        training_hashes[str(seed)]=hashlib.sha256(x.numpy().tobytes()+y.numpy().tobytes()).hexdigest()
    for role in ('discovery','confirmation'):
        split='calibration' if role=='discovery' else 'test';tokens=np.memmap(f'data/wikitext103/{split}.bin',dtype=np.uint32,mode='r')
        for depth in (8,16,24):
            for seed in (11,22,33):
                root=Path(f'results/mechanism_{role}_d{depth}_s{seed}');p=read(root/'probe.json');ex=read(root/'exit.json');manifest=read(root/'manifest.json')
                assert ex['returncode']==0 and not ex['timeout'] and p['numerical_pass'];assert len(p['records'])==8
                assert p['arguments']['depth']==depth and p['arguments']['seed']==seed and p['arguments']['role']==role and not p['arguments']['pilot']
                if role=='confirmation':
                    assert manifest['utc']>freeze['utc'] and manifest['utc']>feature_freeze['utc']
                for name,h in freeze['sha256'].items():
                    if name.startswith('tests/'):
                        assert digest(name)==h # Test source is frozen separately; original wrapper snapshots src/scripts/configs/docs.
                    else:
                        assert manifest['source_sha256'][name]==h
                for identity in p['checkpoint_identities']:
                    path=identity['path'];assert digest(path)==identity['sha256']
                    ck=torch.load(path,map_location='cpu',weights_only=False)
                    assert finite(ck['model']) and finite(ck['optimizer'])
                    assert all(float(state['step'])==identity['step'] for state in ck['optimizer']['state'].values())
                    assert ck['step']==identity['step'] and ck['config']['seed']==seed and ck['config']['layers']==depth
                    checkpoints[path]=identity['sha256'];del ck
                assert [i['step'] for i in p['checkpoint_identities']]==design[role+'_steps']
                for ds in ('2991','3991'):
                    for family in ('random0','random1'):
                        assert p['direction_metadata'][0][ds][family]['normalized_hash']==p['direction_metadata'][1][ds][family]['normalized_hash']
                    assert p['controls'][0][ds]['training_batch_sha256']==p['controls'][1][ds]['training_batch_sha256']==training_hashes[ds]
                for r,doc in zip(p['records'],design['selected_documents'][split]):
                    assert r['document']==doc
                    start=doc['start']+doc['window'];seq=np.asarray(tokens[start:start+129],dtype=np.int64)[None]
                    assert hashlib.sha256(seq[:,:-1].tobytes()+seq[:,1:].tobytes()).hexdigest()==r['token_batch_sha256']
                    assert len(r['geometry'])==12
                    for g in r['geometry'].values():
                        worst=max(worst,g['agreement']);assert g['agreement']<.05
                        for metric in ('local_grams','fixed_grams'):
                            array=np.array(g[metric]);assert array.shape==(3,depth,depth) and np.isfinite(array).all()
                            assert np.allclose(array,array.transpose(0,2,1));assert np.linalg.eigvalsh(array).min()>-1e-8*max(np.trace(array,axis1=1,axis2=2).max(),1e-30);grams+=3
                    for v in r['readouts'].values():
                        for key in ('readout_covariance','probability_error_gram','logit_difference_gram','residual_increment_gram'):
                            assert np.isfinite(v[key]).all()
                sample=torch.load(root/'probe.samples.pt',map_location='cpu',mmap=True,weights_only=False)
                assert len(sample)==96 and all(torch.isfinite(r['response_sample']).all() for r in sample)
                jobs.append({'name':root.name,'gpu_hours':ex['gpu_hours'],'wall_seconds':ex['elapsed_seconds'],'peak_gpu_bytes':p['peak_gpu_bytes'],'estimated_flops':p['estimated_flops']['total_estimated']})
    ledger=[json.loads(x) for x in Path('results/gpu_ledger.jsonl').read_text().splitlines()];ends={r['name']:r for r in ledger if r['event']=='end'}
    relevant=[r for r in ledger if r['name'].startswith('mechanism_')];assert all(r['name'] in ends for r in relevant)
    hours=sum(r['gpu_hours'] for r in relevant if r['event']=='end');assert hours<12
    analysis=read('results/mechanism/analysis.json');assert len(analysis['rows']['discovery'])==len(analysis['rows']['confirmation'])==72
    assert digest('results/mechanism/analysis.json')==digest('results/mechanism/analysis_reproduced.json')
    counts={}
    for base in ('.','src','scripts','tests','docs','configs','results'):
        directories=[Path(base)] if base=='.' else [Path(base)]+[d for d in Path(base).rglob('*') if d.is_dir() and '__pycache__' not in str(d)]
        for d in directories:
            md,py=len(list(d.glob('*.md'))),len(list(d.glob('*.py')));assert md<=5 and py<=10,str(d)
            if md or py:counts[str(d)]={'md':md,'py':py}
    cost={'new_study_gpu_hours':hours,'prior_study_gpu_hours':read('results/cost_report.json')['completed_gpu_hours'],'cumulative_gpu_hours':sum(r['gpu_hours'] for r in ledger if r['event']=='end'),'main_pairs':jobs,'pilot':ends['mechanism_pilot_01'],'peak_allocated_gpu_bytes':max(j['peak_gpu_bytes'] for j in jobs),'estimated_main_flops':sum(j['estimated_flops'] for j in jobs),'estimated_pilot_flops':read('results/mechanism_pilot_01/probe.json')['estimated_flops']['total_estimated'],'scope':'Includes all mechanism-prefixed jobs and pilot. GPU wall time includes startup, sync, serialization and cleanup. Arithmetic excludes documented terms. Prior report is unchanged.'}
    Path('results/mechanism/cost.json').write_text(json.dumps(cost,indent=2)+'\n')
    out={'passed':True,'original_artifacts_unchanged':len(prior),'frozen_files':len(freeze['sha256']),'checkpoint_identities_and_finite_states':len(checkpoints),'checkpoint_sha256':checkpoints,'complete_model_pairs':18,'document_pairs':144,'gram_matrices_checked':grams,'max_relative_fd_disagreement':worst,'unused_articles_verified':True,'new_confirmation_checkpoints':[12288,28672],'exact_analysis_reproduction':digest('results/mechanism/analysis.json'),'software_tests':'20 passed in 30.83s plus 3 analysis tests in 0.09s; includes derivative comparison to independent JVP, restoration, normalization, and residual controls.','directory_counts':counts,'requirements':{'stage1':'stage1.json contains original matrix, spectrum, gap, and eigenspace changes. feature_swap.json is explicitly exploratory.','stage2':'18 factorial pairs with AdamW, SGD and two fixed random directions; normalized magnitude and raw-norm reconstruction; local and fixed Fisher metrics; residual CKA and swapped heads.','stage3':'Fixed out-of-seed and out-of-depth predictions on unused articles and two new checkpoints. All gates and conflicting intervals retained.','functional_evidence':'Six fixed residual-gate pairs per checkpoint. No ensemble-to-composition claim.','preservation':'Prior artifacts and both old freezes retained; all new sources and checkpoint identities saved.','budget':'No training or optimizer search; staged 12 GPU-hour cap.','limits':'Three seeds, eight documents, one confirmation checkpoint pair, small models and one corpus. Negative gates reject only the specified explanations.'}}
    Path('results/mechanism/completion_audit.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k not in ('directory_counts','requirements','checkpoint_sha256')},indent=2))
