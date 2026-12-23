"""Retain secondary spectra, error moments, and complete direction comparisons."""
import json
from pathlib import Path
import numpy as np
from depthresearch.h1 import normalize_gram,spectral_errors
from analyze import gram,interval


def spectrum(g):
    e,v=np.linalg.eigh(normalize_gram(g));q=np.maximum(e,0)/e.sum();positive=q[q>0]
    return {'effective_rank':float(np.exp(-np.sum(positive*np.log(positive)))),'leading_share':float(q[-1]),'relative_gap':float((e[-1]-e[-2])/e[-1]),'eigenvalues':e.tolist()}

rows=[]
for role in ('discovery','confirmation'):
    for depth in (8,16,24):
        for seed in (11,22,33):
            p=json.loads(Path(f'results/mechanism_{role}_d{depth}_s{seed}/probe.json').read_text())
            for r in p['records']:
                ds=str(r['document']['direction_seed'])
                for index in (0,1):
                    readout=r['readouts'][f'{index}_{index}'];cov=np.array(readout['readout_covariance']);means=np.array(readout['readout_nll']);second=cov*127/128+np.outer(means,means);A=np.trace(second)/depth;C=(second.sum()-np.trace(second))/(depth*(depth-1))
                    row={'role':role,'depth':depth,'seed':seed,'doc':r['document']['sha256'],'step':p['checkpoint_identities'][index]['step'],'mean_error_diagonal_A':float(A),'mean_error_offdiagonal_C':float(C),'shared_error_ratio_C_over_A':float(C/A),'error_difference_A_minus_C':float(A-C),'readout_final_mean_kl':float(np.mean(readout['readout_final_kl'])),'nll_covariance_spectrum':spectrum(cov),'vector_error_spectrum':spectrum(readout['probability_error_gram']),'residual_increment_spectrum':spectrum(readout['residual_increment_gram']),'geometry':{}}
                    target=gram(r,index,'adam',index,norms=p['direction_metadata'][index][ds]['adam']['norms'])
                    row['direct_readout_mode_errors']={key:spectral_errors(readout[key],target)['leading_mode'] for key in ('readout_covariance','probability_error_gram','logit_difference_gram','residual_increment_gram')}
                    for family in ('adam','sgd','random0','random1'):
                        source=index if family in ('adam','sgd') else 0
                        for metric in ('local','fixed'):
                            row['geometry'][metric+'_'+family]=spectrum(gram(r,index,family,source,metric))
                    rows.append(row)
a=json.loads(Path('results/mechanism/analysis.json').read_text());scores={}
for depth in (None,8,16,24):
    selected=[r for r in a['rows']['confirmation'] if depth is None or r['depth']==depth]
    scores[str(depth)]={key:{metric:float(np.mean([r['new_scores'][key][metric] for r in selected])) for metric in selected[0]['new_scores'][key]} for key in selected[0]['new_scores']}
changes=[]
for r in a['rows']['confirmation']:
    row={k:r[k] for k in ('seed','depth','doc')}
    for family in ('adam','sgd','random0','random1'):
        for method in ('position','scalar','vector'):
            row[family+'_'+method+'_error_change']=r['new_scores'][f'1_{family}_{method}']['leading_mode']-r['new_scores'][f'0_{family}_{method}']['leading_mode']
    changes.append(row)
change_intervals={str(d):{k:interval(changes,k,d) for k in changes[0] if k not in ('seed','depth','doc')} for d in (None,8,16,24)}
out={'scope':'Secondary measurements and descriptive means. No new hypothesis selection or gate.','rows':rows,'confirmation_prediction_means':scores,'direction_prediction_change_intervals':change_intervals,'direction_prediction_change_rows':changes}
Path('results/mechanism/supplement.json').write_text(json.dumps(out,indent=2)+'\n')
