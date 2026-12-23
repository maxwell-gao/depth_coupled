"""Exploratory attribution of the original frozen predictor's input drift."""
import json
from pathlib import Path
import numpy as np
from depthresearch.h1 import MatrixRidge,pair_features,spectral_errors
from stage1 import interval

old=json.loads(Path('results/h1_analysis.json').read_text());pairs={}
for e in json.loads(Path('configs/probe_manifest_v2.json').read_text()):
    if e['role']!='test':continue
    q=json.loads(Path(e['path']).read_text());key=(q['model_config']['seed'],q['model_config']['layers'],q['arguments']['seed']);pairs.setdefault(key,{})[q['checkpoint_step']]=q
rows=[]
for (seed,depth,direction),pair in pairs.items():
    models=MatrixRidge()
    for k,v in old['fitted_models'][str(seed)]['candidate'].items():setattr(models,k,np.array(v))
    q=[pair[16384],pair[32768]]
    for r0,r1 in zip(q[0]['records'],q[1]['records']):
        assert r0['document_sha256']==r1['document_sha256'];r=[r0,r1];target=np.array(r1['fisher_grams'][1])[1:,1:];scores={}
        for controls in (0,1):
            for readout in (0,1):
                pred=models.predict(pair_features(q[controls],r[readout],'candidate'),depth)
                scores[controls,readout]=spectral_errors(pred,target)['leading_mode']
        row={'seed':seed,'depth':depth,'direction':direction,'doc':r0['document_sha256'],'early_features_late_error':scores[0,0],'late_features_late_error':scores[1,1], 'readout_contribution':.5*((scores[0,1]-scores[0,0])+(scores[1,1]-scores[1,0])), 'control_contribution':.5*((scores[1,0]-scores[0,0])+(scores[1,1]-scores[0,1]))}
        assert abs(row['readout_contribution']+row['control_contribution']-(scores[1,1]-scores[0,0]))<1e-12
        rows.append(row)
out={'scope':'Exploratory fixed-predictor feature swaps, not physical mechanism evidence.','rows':rows,'intervals':{str(d):{f:interval(rows,f,d) for f in ('readout_contribution','control_contribution','early_features_late_error','late_features_late_error')} for d in (None,8,16,24)}}
p=Path('results/mechanism/feature_swap.json')
if p.exists():raise FileExistsError(p)
p.write_text(json.dumps(out,indent=2));print(json.dumps(out['intervals'],indent=2))
