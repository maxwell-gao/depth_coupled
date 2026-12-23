"""Compare saved targets and frozen predictions across training stages."""
import json
from pathlib import Path
import numpy as np
from depthresearch.h1 import MatrixRidge, pair_features, normalize_gram, spectral_errors


def compare(a, b):
    a, b = normalize_gram(a), normalize_gram(b)
    ea, va = np.linalg.eigh(a); eb, vb = np.linalg.eigh(b)
    singular = np.linalg.svd(va[:, -2:].T @ vb[:, -2:], compute_uv=False)
    return {'mode_distance': float(1-(va[:, -1]@vb[:, -1])**2), 'top2_angles_degrees': np.degrees(np.arccos(np.clip(singular, 0, 1))).tolist(), 'matrix_distance': float(np.linalg.norm(a-b)/np.linalg.norm(b)), 'early_spectrum': ea.tolist(), 'late_spectrum': eb.tolist(), 'early_gap': float((ea[-1]-ea[-2])/ea[-1]), 'late_gap': float((eb[-1]-eb[-2])/eb[-1])}


def interval(rows, field, depth=None):
    rows = [r for r in rows if depth is None or r['depth']==depth]
    clusters = {s: np.array([np.mean([r[field] for r in rows if r['seed']==s and r['doc']==d]) for d in sorted({r['doc'] for r in rows})]) for s in (11,22,33)}
    rng=np.random.default_rng(8401)
    draws=[np.mean([rng.choice(clusters[s],len(clusters[s])).mean() for s in rng.choice([11,22,33],3)]) for _ in range(2000)]
    return {'mean':float(np.mean([v.mean() for v in clusters.values()])), 'ci95':np.quantile(draws,[.025,.975]).tolist()}


if __name__=='__main__':
    old=json.loads(Path('results/h1_analysis.json').read_text())
    paired={}
    for entry in json.loads(Path('configs/probe_manifest_v2.json').read_text()):
        if entry['role']!='test': continue
        q=json.loads(Path(entry['path']).read_text());seed=q['model_config']['seed'];depth=q['model_config']['layers']
        model=MatrixRidge()
        for k,v in old['fitted_models'][str(seed)]['candidate'].items():setattr(model,k,np.array(v))
        for r in q['records']:
            key=(seed,depth,q['arguments']['seed'],r['document_sha256'])
            paired.setdefault(key,{})[q['checkpoint_step']]=(normalize_gram(np.array(r['fisher_grams'][1])[1:,1:]),model.predict(pair_features(q,r,'candidate'),depth),np.array(r['readout_covariance']))
    rows=[]
    for (seed,depth,direction,doc),p in paired.items():
        g0,p0,c0=p[16384];g1,p1,c1=p[32768]
        target=compare(g0,g1);pred=compare(p0,p1)
        rows.append({'seed':seed,'depth':depth,'direction':direction,'doc':doc,'target':target,'prediction':pred,'target_mode_drift':target['mode_distance'],'prediction_mode_drift':pred['mode_distance'],'readout_mode_drift':compare(c0,c1)['mode_distance'],'early_error':spectral_errors(p0,g0)['leading_mode'],'late_error':spectral_errors(p1,g1)['leading_mode'],'early_prediction_late_error':spectral_errors(p0,g1)['leading_mode'],'target_matrix_distance':target['matrix_distance']})
    fields=['target_mode_drift','prediction_mode_drift','readout_mode_drift','early_error','late_error','early_prediction_late_error','target_matrix_distance']
    out={'scope':'Exploratory prior-data comparison. Not independent confirmation.','rows':rows,'intervals':{str(d):{f:interval(rows,f,d) for f in fields} for d in (None,8,16,24)}}
    path=Path('results/mechanism/stage1.json')
    if path.exists():raise FileExistsError(path)
    path.write_text(json.dumps(out,indent=2));print(json.dumps(out['intervals'],indent=2))
