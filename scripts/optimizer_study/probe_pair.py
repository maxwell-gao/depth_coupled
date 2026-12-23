"""Measure matched freshly trained models under fixed direction interventions."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from depthresearch.data import TokenStream
from depthresearch.diagnostics import weight_spectra,sampled_fisher_trace
from depthresearch.costs import forward_cost
from depthresearch.optimizer_study.geometry import load_checkpoint,direction_pack,readout_errors,probe_geometry
from depthresearch.optimizer_study.analysis_io import digest

p=argparse.ArgumentParser();p.add_argument('--depth',type=int,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--step',type=int,required=True);p.add_argument('--role',choices=['fit','selection','final'],required=True);p.add_argument('--out',required=True);p.add_argument('--pilot',action='store_true');p.add_argument('--adam-checkpoint');p.add_argument('--muon-checkpoint');a=p.parse_args()
root=Path('results/optimizer_study');protocol=json.loads(Path('configs/optimizer_study/spectral_protocol.json').read_text());documents=json.loads(Path('configs/optimizer_study/documents.json').read_text())[a.role]
if a.pilot:
    if a.role!='fit':raise ValueError('Numerical pilots use calibration only.')
    documents=documents[:1]
else:
    if a.step not in protocol['roles'][a.role]:raise ValueError('Checkpoint role mismatch.')
    if a.role=='final' and not (root/'spectral_selection.json').exists():raise RuntimeError('Freeze predictor selection before final probes.')
start=time.perf_counter();torch.cuda.reset_peak_memory_stats();models=[];packs=[];metadata=[];controls=[];checkpoints=[]
for index,family in enumerate(('adamw','muon')):
    override=a.adam_checkpoint if index==0 else a.muon_checkpoint
    path=Path(override or root/f'train_{family}_d{a.depth}_s{a.seed}/model/step_{a.step}.pt')
    model,opt,ck=load_checkpoint(path);cfg=ck['config'];assert cfg['layers']==a.depth and cfg['seed']==a.seed and ck['step']==a.step and cfg['optimizer']['family']==family
    if checkpoints:assert ck['initial_sha256']==checkpoints[0]['initial_sha256']
    checkpoints.append({'family':family,'path':str(path),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'initial_sha256':ck['initial_sha256'],'config':cfg})
    spectra=weight_spectra(model);values={};meta={};control={}
    for direction_seed in (4991,5991):
        x,y=TokenStream('data/wikitext103/train.bin',128,direction_seed).batch(2,'cuda')
        values[direction_seed],meta[direction_seed],control[direction_seed]=direction_pack(model,opt,x,y)
        control[direction_seed]['weight_spectra']=spectra;control[direction_seed]['sampled_fisher_trace_draws']=sampled_fisher_trace(model,x,draws=4,seed=direction_seed+2)
        control[direction_seed]['training_batch_sha256']=hashlib.sha256(x.cpu().numpy().tobytes()+y.cpu().numpy().tobytes()).hexdigest()
    models.append(model.double());packs.append(values);metadata.append(meta);controls.append(control);del opt,ck
split='test' if a.role=='final' else 'calibration';stream=TokenStream(f'data/wikitext103/{split}.bin',128)
records=[];samples=[];forward_calls=0
for doc in documents:
    assert doc['split']==split
    assert stream.documents[doc['id']]['sha256']==doc['sha256'] and stream.documents[doc['id']]['start']==doc['start']
    assert all(0<=s<stream.documents[doc['id']]['length']-128 for s in doc['windows'])
    seq=torch.from_numpy(np.stack([stream.arr[doc['start']+s:doc['start']+s+129] for s in doc['windows']]).astype(np.int64)).cuda();x,y=seq[:,:-1],seq[:,1:]
    readouts=[];probabilities=[]
    for model in models:
        stats,prob=readout_errors(model,x,y);readouts.append(stats);probabilities.append(prob)
    common=.5*(probabilities[0]+probabilities[1]);forward_calls+=2
    for direction_seed in (4991,5991):
        record={'document':doc,'direction_seed':direction_seed,'token_batch_sha256':hashlib.sha256(x.cpu().numpy().tobytes()+y.cpu().numpy().tobytes()).hexdigest(),'readouts':readouts,'geometry':{}}
        for destination,model in enumerate(models):
            for family in ('native','gradient','random0','random1'):
                for source in ((0,1) if family in ('native','gradient') else (0,)):
                    key=f'{destination}_{family}_{source}'
                    result,sample=probe_geometry(model,x,packs[source][direction_seed][family],common)
                    record['geometry'][key]=result;samples.append({'document_id':doc['id'],'direction_seed':direction_seed,'key':key,'response_sample':sample});forward_calls+=1+6*(a.depth+1)
        records.append(record)
    print(json.dumps({'document':doc['id'],'elapsed_seconds':time.perf_counter()-start,'max_relative_difference':max(g['max_relative_difference'] for r in records[-2:] for g in r['geometry'].values())}),flush=True)
torch.cuda.synchronize();cfg=checkpoints[0]['config'];tokens=256;groups=a.depth+1;forward=tokens*sum(forward_cost(cfg).values())
# Include both Fisher metrics. Some elementwise reductions and eigensolvers are not estimated.
components={'model_forwards':forward_calls*forward,'extra_readout_projections':len(documents)*2*2*tokens*a.depth*cfg['width']*cfg['vocab'],'candidate_and_gradient_backwards':4*6*forward,'sharpness_controls':4*9*forward,'gram_arithmetic':len(records)*12*3*2*tokens*cfg['vocab']*(2*groups*groups+8*groups+1)}
components['total_estimated']=sum(components.values())
result={'data_manifest_sha256':digest('data/wikitext103/manifest.json'),'depth':a.depth,'seed':a.seed,'step':a.step,'role':a.role,'pilot':a.pilot,'checkpoints':checkpoints,'direction_metadata':metadata,'controls':controls,'records':records,'numerical_pass':all(g['max_relative_difference']<.05 for r in records for g in r['geometry'].values()),'peak_gpu_bytes':torch.cuda.max_memory_allocated(),'wall_seconds':time.perf_counter()-start,'estimated_flops':components,'estimate_limits':'Approximate forward/backward and dense Gram work. Excludes candidate optimizer matrix arithmetic, weight eigensolvers, some reductions and serialization. All runtime is charged.','scope':'Directional full-group Grams. Group0 is separate in block prediction scores. Two trained models, fixed parameter coordinates, actual native and explicitly transplanted directions.'}
path=Path(a.out)
if path.exists():raise FileExistsError(path)
path.write_text(json.dumps(result,indent=2)+'\n');torch.save(samples,path.with_suffix('.samples.pt'))
if not result['numerical_pass']:raise RuntimeError('Numerical gate failed; do not interpret spectral results.')
print(json.dumps({'numerical_pass':True,'wall_seconds':result['wall_seconds'],'peak_gpu_bytes':result['peak_gpu_bytes']}),flush=True)
