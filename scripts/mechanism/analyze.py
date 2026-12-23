"""Frozen comparisons for representation, direction, and functional drift."""
import argparse
import json
from pathlib import Path
import numpy as np
from depthresearch.h1 import MatrixRidge,normalize_gram,spectral_errors,pair_features


def dist(a,b):return spectral_errors(a,b)['leading_mode']

def matrix_dist(a,b):
    a,b=normalize_gram(a),normalize_gram(b)
    return float(np.linalg.norm(a-b)/np.linalg.norm(a))

def gram(r,model,family,source,metric='local',norms=None):
    g=np.array(r['geometry'][f'{model}_{family}_{source}'][metric+'_grams'][1])
    if norms is not None:
        scale=np.array(norms)/.1;g=g*np.outer(scale,scale)
    return normalize_gram(g)

def features(r,index,method,depth):
    x=(np.arange(depth)+.5)/depth;i,j=np.meshgrid(x,x,indexing='ij')
    f=[np.ones_like(i),np.eye(depth),(i+j)/2,abs(i-j),(i-j)**2,i*j,np.full_like(i,1/depth)]
    if method!='position':
        readout=r['readouts'][f'{index}_{index}'];key='readout_covariance' if method=='scalar' else 'probability_error_gram'
        g=normalize_gram(readout[key]);std=np.sqrt(np.maximum(np.diag(g),1e-30))
        f.extend([g,g/np.outer(std,std),(g.mean(0)[:,None]+g.mean(0)[None,:])/2])
    return np.stack(f,-1).reshape(depth*depth,-1)

def interval(rows,field,depth=None):
    rows=[r for r in rows if depth is None or r['depth']==depth]
    clusters={s:np.array([np.mean([r[field] for r in rows if r['seed']==s and r['doc']==d]) for d in sorted({r['doc'] for r in rows})]) for s in (11,22,33)}
    rng=np.random.default_rng(92811);values=[np.mean([rng.choice(clusters[s],len(clusters[s])).mean() for s in rng.choice([11,22,33],3)]) for _ in range(2000)]
    return {'mean':float(np.mean([c.mean() for c in clusters.values()])), 'lower':float(np.quantile(values,.025)), 'upper':float(np.quantile(values,.975)), 'per_seed':{str(s):float(c.mean()) for s,c in clusters.items()}}

def build_rows(probe):
    rows=[];depth=probe['arguments']['depth'];seed=probe['arguments']['seed']
    for r in probe['records']:
        dseed=str(r['document']['direction_seed']);meta=probe['direction_metadata'];row={'depth':depth,'seed':seed,'doc':r['document']['sha256'],'record':r,'probe':probe}
        for metric in ('local','fixed'):
            for family in ('adam','sgd'):
                g={(i,j):gram(r,i,family,j,metric) for i in (0,1) for j in (0,1)}
                direction=[dist(g[0,0],g[0,1]),dist(g[1,0],g[1,1])]
                model=[dist(g[0,0],g[1,0]),dist(g[0,1],g[1,1])]
                row[f'{metric}_{family}_direction_effect']=float(np.mean(direction));row[f'{metric}_{family}_model_effect']=float(np.mean(model))
                row[f'{metric}_{family}_direction_minus_model_0']=direction[0]-model[0]
                row[f'{metric}_{family}_direction_minus_model_1']=direction[1]-model[1]
                row[f'{metric}_{family}_drift']=dist(g[0,0],g[1,1])
                row[f'{metric}_{family}_matrix_drift']=matrix_dist(g[0,0],g[1,1])
                raw=[gram(r,i,family,i,metric,meta[i][dseed][family]['norms']) for i in (0,1)]
                row[f'{metric}_{family}_raw_drift']=dist(*raw)
            for family in ('random0','random1'):
                row[f'{metric}_{family}_drift']=dist(gram(r,0,family,0,metric),gram(r,1,family,0,metric))
            row[f'{metric}_adam_minus_sgd_drift']=row[f'{metric}_adam_drift']-row[f'{metric}_sgd_drift']
            row[f'{metric}_adam_minus_random_drift']=row[f'{metric}_adam_drift']-np.mean([row[f'{metric}_{family}_drift'] for family in ('random0','random1')])
        row['representation_cka_distance']=float(np.mean([v['cka_distance'] for v in r['representations']]))
        row['scalar_matrix_drift']=matrix_dist(r['readouts']['0_0']['readout_covariance'],r['readouts']['1_1']['readout_covariance'])
        row['scalar_mode_drift']=dist(r['readouts']['0_0']['readout_covariance'],r['readouts']['1_1']['readout_covariance'])
        row['vector_mode_drift']=dist(r['readouts']['0_0']['probability_error_gram'],r['readouts']['1_1']['probability_error_gram'])
        row['head_only_mode_drift']=dist(r['readouts']['0_0']['readout_covariance'],r['readouts']['0_1']['readout_covariance'])
        row['state_only_mode_drift']=dist(r['readouts']['0_0']['readout_covariance'],r['readouts']['1_0']['readout_covariance'])
        row['interaction_early']=float(np.mean([p['mixed_energy_ratio'] for p in r['interactions']['0']]))
        row['interaction_late']=float(np.mean([p['mixed_energy_ratio'] for p in r['interactions']['1']]))
        row['interaction_change']=row['interaction_late']-row['interaction_early']
        row['interaction_relative_change']=row['interaction_change']/max(row['interaction_early'],1e-30)
        # Direction-only finite intervention already holds both model and Fisher metric fixed.
        row['direction_drift_feature']=row['fixed_adam_direction_effect']
        rows.append(row)
    return rows


def drift_x(row,kind):
    f=[1.,1/row['depth'],row['depth']/24]
    if kind=='representation':f += [row['representation_cka_distance'],row['scalar_matrix_drift']]
    if kind=='direction':f += [row['direction_drift_feature']]
    if kind=='interaction':f += [row['interaction_relative_change']]
    return np.array(f)


def scalar_ridge(train,test,kind):
    x=np.stack([drift_x(r,kind) for r in train]);y=np.array([r['local_adam_raw_drift'] for r in train]);mean=x.mean(0);scale=x.std(0);scale[scale<1e-12]=1;mean[0]=0;scale[0]=1
    z=(x-mean)/scale;penalty=np.eye(x.shape[1])*.1;penalty[0,0]=0
    coef=np.linalg.solve(z.T@z/len(z)+penalty,z.T@y/len(z))
    return [float(np.clip(((drift_x(r,kind)-mean)/scale)@coef,0,1)) for r in test]


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);a=p.parse_args();path=Path(a.out)
    if path.exists():raise FileExistsError(path)
    plan=json.loads(Path('configs/mechanism/study.json').read_text());items={}
    for role in ('discovery','confirmation'):
        items[role]=[]
        for depth in (8,16,24):
            for seed in (11,22,33):
                q=json.loads(Path(f'results/mechanism_{role}_d{depth}_s{seed}/probe.json').read_text())
                assert q['numerical_pass'] and len(q['records'])==8
                items[role]+=build_rows(q)
    old=json.loads(Path('results/h1_analysis.json').read_text())
    predictions=[]
    for seed in (11,22,33):
        train=[r for r in items['discovery'] if r['depth'] in (8,16) and r['seed']!=seed];test=[r for r in items['confirmation'] if r['seed']==seed]
        for row in test:row['new_scores']={}
        for family in ('adam','sgd','random0','random1'):
            for method in ('position','scalar','vector'):
                xx=[];yy=[];ww=[]
                for row in train:
                    depth=row['depth'];r=row['record'];meta=row['probe']['direction_metadata'];ds=str(r['document']['direction_seed'])
                    norms=meta[0][ds][family]['norms'] if family in ('adam','sgd') else None
                    xx.append(features(r,0,method,depth));yy.append(gram(r,0,family,0,norms=norms).ravel());ww.append(np.full(depth*depth,1/(depth*depth)))
                model=MatrixRidge().fit(xx,yy,ww)
                for row in test:
                    depth=row['depth'];r=row['record'];ds=str(r['document']['direction_seed'])
                    for index in (0,1):
                        norms=row['probe']['direction_metadata'][index][ds][family]['norms'] if family in ('adam','sgd') else None
                        target=gram(r,index,family,index if family in ('adam','sgd') else 0,norms=norms)
                        pred=model.predict(features(r,index,method,depth),depth)
                        row['new_scores'][f'{index}_{family}_{method}']=spectral_errors(pred,target)
        for row in test:
            for index in (0,1):
                for baseline in ('scalar','position'):
                    for family in ('adam','sgd','random0','random1'):
                        row[f'{index}_{family}_{baseline}_minus_vector']=row['new_scores'][f'{index}_{family}_{baseline}']['leading_mode']-row['new_scores'][f'{index}_{family}_vector']['leading_mode']
            # Original frozen model: new observations, unchanged coefficients.
            r=row['record'];ds=str(r['document']['direction_seed']);row['original_scores']={}
            for index in (0,1):
                q={'directions':row['probe']['controls'][index][ds],'arguments':{'batch':1,'seed':int(ds)},'model_config':{'context':128},'checkpoint_sha256':row['probe']['checkpoint_identities'][index]['sha256']}
                record={**r['readouts'][f'{index}_{index}'],'document_sha256':row['doc']}
                target=gram(r,index,'adam',index,norms=row['probe']['direction_metadata'][index][ds]['adam']['norms'])
                for method in ('candidate','position','gradient','update','sharpness','controls'):
                    model=MatrixRidge()
                    for k,v in old['fitted_models'][str(seed)][method].items():setattr(model,k,np.array(v))
                    row['original_scores'][f'{index}_{method}']=spectral_errors(model.predict(pair_features(q,record,method),row['depth']),target)
                row[f'{index}_original_candidate_mode_error']=row['original_scores'][f'{index}_candidate']['leading_mode']
            row['original_mode_error_change']=row['1_original_candidate_mode_error']-row['0_original_candidate_mode_error']
        for kind in ('depth','representation','direction','interaction'):
            for row,pred in zip(test,scalar_ridge(train,test,kind)):
                row[f'{kind}_drift_prediction']=pred;row[f'{kind}_drift_squared_error']=(pred-row['local_adam_raw_drift'])**2
        for row in test:
            for kind in ('representation','direction','interaction'):
                row[f'{kind}_drift_mse_improvement']=row['depth_drift_squared_error']-row[f'{kind}_drift_squared_error']
    clean={role:[{k:v for k,v in row.items() if k not in ('record','probe')} for row in rows] for role,rows in items.items()}
    intervals={role:{str(depth):{field:interval(rows,field,depth) for field,value in rows[0].items() if isinstance(value,(float,np.floating))} for depth in (None,8,16,24)} for role,rows in clean.items()}
    confirm=intervals['confirmation']
    support_a=all(confirm[str(d)][f'1_adam_{b}_minus_vector']['lower']>0 for d in (None,24) for b in ('scalar','position'))
    support_b=all(confirm[str(d)][field]['lower']>0 for d in (None,24) for field in ('fixed_adam_direction_minus_model_0','fixed_adam_direction_minus_model_1','fixed_adam_minus_sgd_drift','fixed_adam_minus_random_drift'))
    support_c=all(confirm[str(d)]['interaction_drift_mse_improvement']['lower']>0 for d in (None,24)) and all(len({np.sign(v) for v in confirm[str(d)]['interaction_change']['per_seed'].values()})==1 and (confirm[str(d)]['interaction_change']['lower']>0 or confirm[str(d)]['interaction_change']['upper']<0) for d in (None,24))
    result={'rows':clean,'intervals':intervals,'gates':{'H-A_vector_information_condition':support_a,'H-B_AdamW_specific_direction_dominance':support_b,'H-C_interaction_transfer':support_c},'limits':['Three seeds and eight articles per split.','One checkpoint pair for discovery and one for confirmation.','Direction interventions in fixed parameter coordinates do not measure full Jacobian stability.','H-A vector advantage alone would not establish readout-map drift as a cause.','No ensemble-to-composition claim follows from residual interactions.','Original test data used only for exploratory Stage1. New predictors fitted only on discovery calibration at depth8/16 and other seeds.']}
    path.write_text(json.dumps(result,indent=2));print(json.dumps({'gates':result['gates'],'confirmation_pooled':confirm['None']},indent=2))
