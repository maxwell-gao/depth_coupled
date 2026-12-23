"""Run the fixed equal optimizer search. Final test articles are never used."""
import hashlib,json,math,os,subprocess,sys
from pathlib import Path
import torch

root=Path('results/optimizer_study');config_root=Path('configs/optimizer_study');plan=json.loads((config_root/'study.json').read_text());freeze=json.loads((config_root/'training_freeze.json').read_text())

def verify():
    for p,h in freeze['sha256'].items():assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h,p

def finite(x):
    if torch.is_tensor(x):return bool(torch.isfinite(x).all())
    if isinstance(x,dict):return all(finite(v) for v in x.values())
    if isinstance(x,(list,tuple)):return all(finite(v) for v in x)
    return True

pilots={family:json.loads((root/f'pilot_{family}/model/completion.json').read_text()) for family in ('adamw','muon')}

def estimate(family,depth,steps):return 30+pilots[family]['wall_seconds']/256*steps*(depth/8)

projected=sum(12*estimate(f,8,8192)+2*estimate(f,16,8192) for f in pilots)*4/3600
assert projected<29,'The fixed search does not fit calibration budget.'
(root/'development_projection.json').write_text(json.dumps({'expected_gpu_hours':projected,'method':'Pilot model wall time scaled by steps and depth, plus30 seconds per launch. Timeout is1.5x estimate plus60 seconds.','jobs_round1':24,'jobs_round2':4},indent=2))
results=[];identities={}

def run(name,cfg_path):
    verify();cfg=json.loads(cfg_path.read_text());path=root/name
    if path.exists():raise FileExistsError(path)
    seconds=math.ceil(1.5*estimate(cfg['optimizer']['family'],cfg['layers'],cfg['steps'])+60)
    print('Launch',name,'expected_seconds',estimate(cfg['optimizer']['family'],cfg['layers'],cfg['steps']),'limit',seconds,flush=True)
    command=[sys.executable,'scripts/optimizer_study/run_job.py','--name',name,'--stage','calibration','--gpus','4','--seconds',str(seconds),'--',sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=4','scripts/optimizer_study/train.py','--config',str(cfg_path),'--out',str(path/'model')]
    result=subprocess.run(command,env={**os.environ,'OMP_NUM_THREADS':'4'})
    if result.returncode:
        console=(path/'console.log').read_text()
        if 'Nonfinite training loss.' in console or 'Nonfinite validation loss.' in console:
            return {'name':name,'valid':False,'reason':'Nonfinite candidate; retained and excluded by the fixed rule.'}
        raise RuntimeError('Infrastructure or resource failure. Stop the development queue: '+name)
    complete=json.loads((path/'model/completion.json').read_text());rows=[json.loads(x) for x in (path/'model/metrics.jsonl').read_text().splitlines()]
    assert complete['steps']==cfg['steps'] and complete['numerical_pass']
    ck=torch.load(path/f"model/step_{cfg['steps']}.pt",map_location='cpu',weights_only=False);assert finite(ck['model']) and finite(ck['optimizer']);del ck
    key=(cfg['layers'],cfg['seed'],cfg['steps']);value=(complete['initial_sha256'],complete['training_stream_sha256_by_rank'])
    if key in identities:assert identities[key]==value,'Initialization or token stream mismatch'
    identities[key]=value
    score=sum(row['val_nll'] for row in rows[-2:])/2
    assert math.isfinite(score)
    return {'name':name,'valid':True,'score':score,'config':str(cfg_path),'initial_sha256':complete['initial_sha256'],'training_stream_sha256_by_rank':complete['training_stream_sha256_by_rank']}

# Alternate optimizer families to keep the run order balanced.
for index in range(12):
    for family in ('adamw','muon'):
        candidate=plan['development']['candidates'][family][index]
        row=run('dev1_'+candidate['id'],config_root/f"dev_{candidate['id']}.json");row.update(family=family,candidate=candidate['id'],round=1);results.append(row)
        (root/'development_progress.json').write_text(json.dumps(results,indent=2))
selected={}
for family in ('adamw','muon'):
    eligible=[r for r in results if r['family']==family and r['valid']]
    assert len(eligible)>=2,'Too few stable candidates for the fixed second round.'
    ranked=sorted(eligible,key=lambda r:(r['score'],json.loads(Path(r['config']).read_text())['optimizer']['lr'],r['candidate']))[:2]
    for row in ranked:
        cfg=json.loads(Path(row['config']).read_text());cfg.update(layers=16,seed=202)
        path=config_root/f"dev2_{row['candidate']}.json";path.write_text(json.dumps(cfg,indent=2)+'\n')
        second=run('dev2_'+row['candidate'],path);second.update(family=family,candidate=row['candidate'],round=2);results.append(second)
        (root/'development_progress.json').write_text(json.dumps(results,indent=2))
    final=[]
    for row in ranked:
        second=next(r for r in results if r['round']==2 and r['candidate']==row['candidate'])
        if second['valid']:final.append((.5*(row['score']+second['score']),row))
    assert final,'No stable finalist'
    score,winner=min(final,key=lambda v:(v[0],json.loads(Path(v[1]['config']).read_text())['optimizer']['lr'],v[1]['candidate']))
    selected[family]={'candidate':winner['candidate'],'selection_score':score,'optimizer':json.loads(Path(winner['config']).read_text())['optimizer']}
output={'selected':selected,'all_results':results,'scope':'Validation-only fixed search. No final-test article or spectral target used.','paired_initialization_and_token_hashes_verified':True}
(root/'development_selection.json').write_text(json.dumps(output,indent=2)+'\n');print(json.dumps({'selected':selected}),flush=True)
