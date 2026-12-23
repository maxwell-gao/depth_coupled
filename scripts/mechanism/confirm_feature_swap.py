"""Predeclared replication of fixed-predictor feature attribution on new data."""
import json
from pathlib import Path
import numpy as np
from depthresearch.h1 import MatrixRidge,pair_features,spectral_errors
from analyze import gram,interval

old=json.loads(Path('results/h1_analysis.json').read_text());rows=[]
for depth in (8,16,24):
    for seed in (11,22,33):
        q=json.loads(Path(f'results/mechanism_confirmation_d{depth}_s{seed}/probe.json').read_text());model=MatrixRidge()
        for k,v in old['fitted_models'][str(seed)]['candidate'].items():setattr(model,k,np.array(v))
        for r in q['records']:
            ds=str(r['document']['direction_seed']);target=gram(r,1,'adam',1,norms=q['direction_metadata'][1][ds]['adam']['norms']);scores={}
            for control in (0,1):
                probe={'directions':q['controls'][control][ds],'arguments':{'batch':1,'seed':int(ds)},'model_config':{'context':128}}
                for readout in (0,1):
                    prediction=model.predict(pair_features(probe,r['readouts'][f'{readout}_{readout}'],'candidate'),depth)
                    scores[control,readout]=spectral_errors(prediction,target)['leading_mode']
            rows.append({'seed':seed,'depth':depth,'doc':r['document']['sha256'],'readout_contribution':.5*((scores[0,1]-scores[0,0])+(scores[1,1]-scores[1,0])),'control_contribution':.5*((scores[1,0]-scores[0,0])+(scores[1,1]-scores[0,1])),'total_error_change':scores[1,1]-scores[0,0]})
intervals={str(d):{f:interval(rows,f,d) for f in ('readout_contribution','control_contribution','total_error_change')} for d in (None,8,16,24)}
passed=all(intervals[str(d)]['control_contribution']['lower']>0 and intervals[str(d)]['readout_contribution']['upper']<0 for d in (None,24))
out={'scope':'New checkpoint and unused article replication of the fixed original model feature intervention. Physical mechanism is not identified by this test.','replication_pass':passed,'intervals':intervals,'rows':rows}
p=Path('results/mechanism/confirmed_feature_swap.json')
if p.exists():raise FileExistsError(p)
p.write_text(json.dumps(out,indent=2));print(json.dumps({'replication_pass':passed,'intervals':intervals},indent=2))
