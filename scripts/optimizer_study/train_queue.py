"""Run fresh matched training after the fixed development search succeeds."""
import hashlib,json,math,os,subprocess,sys
from pathlib import Path
import torch

root=Path('results/optimizer_study');config_root=Path('configs/optimizer_study');plan=json.loads((config_root/'study.json').read_text());selection=json.loads((root/'development_selection.json').read_text());freeze=json.loads((config_root/'training_freeze.json').read_text())
assert selection['paired_initialization_and_token_hashes_verified']

def verify():
    for path,digest in freeze['sha256'].items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path

def finite(x):
    if torch.is_tensor(x):return bool(torch.isfinite(x).all())
    if isinstance(x,dict):return all(finite(v) for v in x.values())
    if isinstance(x,(list,tuple)):return all(finite(v) for v in x)
    return True

pilots={family:json.loads((root/f'pilot_{family}/model/completion.json').read_text()) for family in ('adamw','muon')}
jobs=[]
for depth in plan['main']['depths']:
    for seed in plan['main']['seeds']:
        for family in ('adamw','muon'):
            cfg={**plan['architecture'],'layers':depth,'seed':seed,'steps':plan['main']['steps'],'save_steps':plan['main']['save_steps'],'optimizer':selection['selected'][family]['optimizer']}
            name=f'train_{family}_d{depth}_s{seed}';path=config_root/f'{name}.json'
            path.write_text(json.dumps(cfg,indent=2)+'\n')
            estimate=30+pilots[family]['wall_seconds']/256*cfg['steps']*(depth/8)
            jobs.append({'name':name,'config':str(path),'expected_gpu_hours':estimate*4/3600,'limit_seconds':math.ceil(1.5*estimate+120)})
assert sum(j['expected_gpu_hours'] for j in jobs)<220
(root/'main_training_schedule.json').write_text(json.dumps({'jobs':jobs,'expected_gpu_hours':sum(j['expected_gpu_hours'] for j in jobs),'selection_sha256':hashlib.sha256((root/'development_selection.json').read_bytes()).hexdigest()},indent=2)+'\n')
paired={};audits=[]
for job in jobs:
    verify();name=job['name'];run=root/name;assert not run.exists(),name
    cfg=json.loads(Path(job['config']).read_text())
    print('Launch',name,'expected_GPUh',job['expected_gpu_hours'],flush=True)
    command=[sys.executable,'scripts/optimizer_study/run_job.py','--name',name,'--stage','training','--gpus','4','--seconds',str(job['limit_seconds']),'--',sys.executable,'-m','torch.distributed.run','--standalone','--nproc_per_node=4','scripts/optimizer_study/train.py','--config',job['config'],'--out',str(run/'model')]
    subprocess.run(command,check=True,env={**os.environ,'OMP_NUM_THREADS':'4'})
    complete=json.loads((run/'model/completion.json').read_text());assert complete['steps']==plan['main']['steps'] and complete['tokens']==plan['main']['tokens_per_run']
    key=(cfg['layers'],cfg['seed']);identity=(complete['initial_sha256'],complete['training_stream_sha256_by_rank'])
    if key in paired:assert paired[key]==identity,'Paired initialization or token order differs'
    paired[key]=identity
    states=[]
    for step in cfg['save_steps']:
        path=run/f'model/step_{step}.pt';ck=torch.load(path,map_location='cpu',weights_only=False)
        assert ck['step']==step and ck['config']==cfg and finite(ck['model']) and finite(ck['optimizer'])
        assert all(float(v['step'])==step for v in ck['optimizer']['adam']['state'].values())
        if ck['optimizer']['matrix']:assert all(v['step']==step for v in ck['optimizer']['matrix']['state'].values())
        states.append({'step':step,'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'state_finite':True});del ck
    audit={'passed':True,'initial_sha256':complete['initial_sha256'],'training_stream_sha256_by_rank':complete['training_stream_sha256_by_rank'],'checkpoints':states};(run/'checkpoint_audit.json').write_text(json.dumps(audit,indent=2)+'\n');audits.append({'run':name,**audit})
    (root/'main_training_progress.json').write_text(json.dumps(audits,indent=2)+'\n')
(root/'main_training_complete.json').write_text(json.dumps({'passed':True,'runs':len(jobs),'matched_pairs':len(paired),'tokens_per_run':plan['main']['tokens_per_run']},indent=2)+'\n');print('All fresh training pairs complete and audited.',flush=True)
