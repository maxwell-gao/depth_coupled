"""Describe readout error moments without selecting a spectral predictor."""
import numpy as np


def moments(matrix):
    matrix=np.asarray(matrix,dtype=float);depth=len(matrix)
    if matrix.shape!=(depth,depth) or depth<2 or not np.isfinite(matrix).all():raise ValueError('Invalid error moment matrix.')
    a=float(np.trace(matrix)/depth);c=float((matrix.sum()-np.trace(matrix))/(depth*(depth-1)))
    values=np.maximum(np.linalg.eigvalsh((matrix+matrix.T)/2),0)
    if values.sum()<=0:raise ValueError('Zero error moment matrix.')
    shares=values/values.sum();positive=shares[shares>0]
    identity=c+(a-c)/depth
    if not np.isclose(identity,matrix.mean(),rtol=1e-10,atol=1e-12):raise ValueError('Moment identity failed.')
    return {'A':a,'C':c,'A_minus_C':a-c,'C_over_A':c/max(a,1e-30),
            'mean_error_second_moment':float(matrix.mean()),
            'diagonal_coefficient_of_variation':float(np.std(np.diag(matrix))/max(abs(a),1e-30)),
            'effective_rank':float(np.exp(-np.sum(positive*np.log(positive)))),
            'leading_share':float(shares[-1])}


def stats(readout):
    means=np.asarray(readout['readout_nll']);covariance=np.asarray(readout['readout_covariance'])
    # The saved scalar covariance has the sample denominator255 for256 token positions.
    scalar=covariance*255/256+np.outer(means,means)
    matrices={'scalar_second':scalar,'scalar_covariance':covariance,
              'vector_second':readout['vector_second_moment'],'vector_covariance':readout['vector_covariance']}
    result={f'{name}.{key}':value for name,matrix in matrices.items() for key,value in moments(matrix).items()}
    result['final_nll']=float(readout['final_nll'])
    return result


def paired_interval(values):
    values=np.asarray(values,dtype=float)
    if values.ndim!=2 or values.shape[0]!=3 or not np.isfinite(values).all():raise ValueError('Three matched seed/article arrays are required.')
    rng=np.random.default_rng(82419);seeds=rng.integers(0,3,(2000,3));docs=rng.integers(0,values.shape[1],(2000,3,values.shape[1]))
    draws=values[seeds[:,:,None],docs].mean((1,2));low,high=np.quantile(draws,[.025,.975])
    return {'mean':float(values.mean()),'lower':float(low),'upper':float(high),'per_seed':values.mean(1).tolist(),'articles':values.shape[1]}


def describe(probes):
    rows=[]
    for q in probes:
        unique={}
        for r in q['records']:
            sha=r['document']['sha256']
            if sha in unique:
                if unique[sha]!=r['readouts']:raise ValueError('Direction batches changed fixed readout measurements.')
                continue
            unique[sha]=r['readouts']
            for family,readout in zip(('adamw','muon'),r['readouts']):
                rows.append({'role':q['role'],'step':q['step'],'depth':q['depth'],'seed':q['seed'],
                             'document_sha256':sha,'family':family,'stats':stats(readout),
                             'layer_nll':readout['readout_nll']})
    lookup={(r['role'],r['step'],r['depth'],r['seed'],r['document_sha256'],r['family']):r['stats'] for r in rows}
    if len(lookup)!=len(rows):raise ValueError('Duplicate readout identity.')
    contrasts=[];changes=[]
    for role in sorted({r['role'] for r in rows}):
        steps=sorted({r['step'] for r in rows if r['role']==role})
        if len(steps)!=2:raise ValueError('Each article role must have two matched checkpoints.')
        for depth in (8,16,24):
            docs=sorted({r['document_sha256'] for r in rows if r['role']==role and r['depth']==depth})
            metrics=next(iter(lookup.values())).keys()
            for step in steps:
                result={metric:paired_interval([[lookup[role,step,depth,seed,doc,'muon'][metric]-lookup[role,step,depth,seed,doc,'adamw'][metric] for doc in docs] for seed in (11,22,33)]) for metric in metrics}
                contrasts.append({'role':role,'depth':depth,'step':step,'contrast':'Muon minus AdamW at matched tokens','metrics':result})
            for family in ('adamw','muon'):
                result={metric:paired_interval([[lookup[role,steps[1],depth,seed,doc,family][metric]-lookup[role,steps[0],depth,seed,doc,family][metric] for doc in docs] for seed in (11,22,33)]) for metric in metrics}
                changes.append({'role':role,'depth':depth,'family':family,'steps':steps,'contrast':'Later minus earlier on the same articles','metrics':result})
    return {'rows':rows,'optimizer_contrasts':contrasts,'checkpoint_changes':changes,
            'limits':'Descriptive paired intervals, with three seeds and article clusters. Direction batches do not duplicate readout samples. Different article roles are not pooled across time. C+(A-C)/L is an exact moment identity for the mean error vector or mean scalar error; it is not proof of an inverse-depth law, final prediction equivalence, or a Jacobian relation. These results do not change any confirmation gate.'}
