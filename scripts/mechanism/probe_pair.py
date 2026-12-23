"""Measure one fixed model pair without changing trained weights."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import torch
from depthresearch.data import TokenStream
from depthresearch.diagnostics import weight_spectra,sampled_fisher_trace
from depthresearch.costs import forward_cost
from depthresearch.mechanism.measure import load_model,directions,forward_states,readout_stats,residual_comparison,geometry,interactions,tensor_hash

p=argparse.ArgumentParser();p.add_argument('--depth',type=int,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--role',choices=['discovery','confirmation'],required=True);p.add_argument('--out',required=True);p.add_argument('--pilot',action='store_true');a=p.parse_args()
plan=json.loads(Path('configs/mechanism/study.json').read_text());design=plan['design'];steps=design[a.role+'_steps'];split='calibration' if a.role=='discovery' else 'test'
start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
models=[];sets=[];metas=[];controls=[];identities=[]
for step in steps:
    path=Path(f'results/h1_train_d{a.depth}_s{a.seed}/model/step_{step}.pt')
    model,opt,cfg=load_model(path);model_sets={};model_meta={};model_control={}
    spectra=weight_spectra(model)
    for seed in design['direction_seeds']:
        x,y=TokenStream('data/wikitext103/train.bin',128,seed).batch(2,'cuda')
        value,meta,control=directions(model,opt,x,y)
        control['weight_spectra']=spectra;control['sampled_fisher_trace_draws']=sampled_fisher_trace(model,x,draws=4,seed=seed+2)
        control['training_batch_sha256']=tensor_hash([x,y])
        model_sets[seed]=value;model_meta[seed]=meta;model_control[seed]=control
    models.append(model.double());sets.append(model_sets);metas.append(model_meta);controls.append(model_control)
    identities.append({'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'step':step,'config':cfg})
    del opt
stream=TokenStream(f'data/wikitext103/{split}.bin',128)
docs=design['selected_documents'][split][:1] if a.pilot else design['selected_documents'][split]
records=[];audit=[]
for doc in docs:
    offset=doc['start']+doc['window'];seq=torch.tensor(stream.arr[offset:offset+129].astype('int64'),device='cuda')[None];x,y=seq[:,:-1],seq[:,1:]
    with torch.no_grad():
        forwards=[forward_states(m,x) for m in models]
        refprob=forwards[0][0].softmax(-1)
        r={'document':doc,'token_batch_sha256':tensor_hash([x,y]),'representations':residual_comparison(forwards[0][1],forwards[1][1]),'readouts':{},'interactions':{},'geometry':{}}
        for state_index,(final,states,inc) in enumerate(forwards):
            for head_index,m in enumerate(models):
                r['readouts'][f'{state_index}_{head_index}']=readout_stats(m,states,inc,y,final)
            r['interactions'][str(state_index)]=interactions(models[state_index],x,final)
        direction_seed=doc['direction_seed']
        for model_index,m in enumerate(models):
            for family in ('adam','sgd','random0','random1'):
                for source in ((0,1) if family in ('adam','sgd') else (0,)):
                    key=f'{model_index}_{family}_{source}'
                    result,raw=geometry(m,x,sets[source][direction_seed][family],refprob,design['finite_difference_scales'])
                    r['geometry'][key]=result
                    audit.append({'document_id':doc['id'],'key':key,'response_sample':raw})
        records.append(r)
    print(json.dumps({'document':doc['id'],'max_agreement':max(g['agreement'] for g in r['geometry'].values()),'elapsed':time.perf_counter()-start}),flush=True)
torch.cuda.synchronize()
# Approximate model forward/backward work and dense Gram products. Count both metrics.
fwd=128*sum(forward_cost(cfg).values());l=a.depth;n=len(docs)
fd_forwards=n*12*(1+6*l)
readout_forwards=n*(2+2*(6+6)) # two native passes and six single plus six paired interventions per model
extra_heads=n*4*l*2*128*cfg['width']*cfg['vocab']
candidate_control=2*2*(3+3+9)*2*fwd
flops={'forward_backward_estimate':int((fd_forwards+readout_forwards)*fwd+extra_heads+candidate_control),'fisher_gram_estimate':int(n*12*3*2*128*cfg['vocab']*(2*l*l+8*l+1))}
flops['total_estimated']=sum(flops.values())
out={'arguments':vars(a),'checkpoint_identities':identities,'direction_metadata':metas,'controls':controls,'records':records,'numerical_pass':all(g['agreement']<.05 for r in records for g in r['geometry'].values()),'wall_seconds':time.perf_counter()-start,'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'estimated_flops':flops,'estimate_limits':'Approximate forward/backward and dense Gram work. Excludes weight eigensolvers, CKA, optimizer elementwise work, and some readout reductions. Both metric Gram costs counted. Not measured hardware FLOPs.','scope':'Block-only directional Grams with normalized groups; no full Jacobian. Fixed early probabilities separate output-metric drift.'}
path=Path(a.out)
if path.exists():raise FileExistsError(path)
path.write_text(json.dumps(out,indent=2));torch.save(audit,path.with_suffix('.samples.pt'))
if not out['numerical_pass']:raise RuntimeError('Numerical gate failed; stop interpretation.')
print(json.dumps({'complete':True,'wall_seconds':out['wall_seconds'],'peak_gpu_bytes':out['peak_gpu_bytes']}),flush=True)
