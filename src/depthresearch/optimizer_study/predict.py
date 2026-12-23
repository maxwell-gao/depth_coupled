"""Fixed scalar/vector matrix features for the new optimizer study."""
import hashlib
import numpy as np
from depthresearch.h1 import pair_features,normalize_gram

BASELINES=('constant','depth','position','gradient','update','weight','sharpness','controls')
CANDIDATES=('position_scalar','position_vector','controls_scalar','controls_vector')
TARGETS=('natural_native','normalized_common')


def native_target(probe,record,model_index,target_mode):
    if target_mode not in TARGETS:raise ValueError(target_mode)
    key=f'{model_index}_native_{model_index}'
    metric='native_metric_grams' if target_mode=='natural_native' else 'common_metric_grams'
    full=np.asarray(record['geometry'][key][metric][1],dtype=float)
    if target_mode=='natural_native':
        norms=np.asarray(probe['direction_metadata'][model_index][str(record['direction_seed'])]['native']['natural_norms'])/.1
        full=full*np.outer(norms,norms)
    return normalize_gram(full[1:,1:]),float(full[0,0]/np.trace(full))


def _pair(v):
    return [(v[:,None]+v[None,:])/2,abs(v[:,None]-v[None,:]),v[:,None]*v[None,:]]


def features(probe,record,model_index,method,shuffle=False):
    readout=record['readouts'][model_index];depth=len(readout['readout_nll'])
    controls=probe['controls'][model_index][str(record['direction_seed'])]
    pseudo={'directions':controls,'arguments':{'batch':2,'seed':record['direction_seed']},'model_config':{'context':128}}
    if method in BASELINES:
        if method=='depth':
            constant=pair_features(pseudo,readout,'constant')
            return np.column_stack([constant,np.full(depth*depth,1/depth),np.eye(depth).ravel()/depth])
        return pair_features(pseudo,readout,method)
    if method not in CANDIDATES:raise ValueError(method)
    base,kind=method.split('_');prefix=pair_features(pseudo,readout,base)
    order=np.arange(depth)
    if shuffle:
        identity=f"{probe['checkpoints'][model_index]['sha256']}:{record['document']['sha256']}:{record['direction_seed']}:{kind}"
        order=np.random.default_rng(int(hashlib.sha256(identity.encode()).hexdigest()[:16],16)).permutation(depth)
    if kind=='scalar':
        covariance=np.asarray(readout['readout_covariance'])[np.ix_(order,order)]
        mean=np.asarray(readout['readout_nll'])[order]
        n=2*128;second=covariance*(n-1)/n+np.outer(mean,mean)
        scale=max(np.trace(covariance)/depth,1e-30);std=np.sqrt(np.maximum(np.diag(covariance),1e-30))
        extra=[covariance/scale,covariance/np.outer(std,std),second/max(np.trace(second)/depth,1e-30)]
        extra+=_pair(mean)+_pair(covariance.mean(1)/scale)
    else:
        second=np.asarray(readout['vector_second_moment'])[np.ix_(order,order)]
        covariance=np.asarray(readout['vector_covariance'])[np.ix_(order,order)]
        scale=max(np.trace(second)/depth,1e-30);std=np.sqrt(np.maximum(np.diag(second),1e-30))
        extra=[second/scale,second/np.outer(std,std),covariance/max(np.trace(covariance)/depth,1e-30)]
        extra+=_pair(np.diag(second))+_pair(covariance.mean(1)/max(np.trace(covariance)/depth,1e-30))
    A=np.trace(second)/depth;C=(second.sum()-np.trace(second))/(depth*(depth-1))
    extra += [np.full((depth,depth),v) for v in (A,C,A-C,C/max(A,1e-30))]
    result=np.column_stack([prefix,np.stack(extra,-1).reshape(depth*depth,-1)])
    if not np.isfinite(result).all():raise ValueError('Nonfinite input features.')
    return result


def identity_features(depth,step,model_index,direction_index,kind):
    pos=(np.arange(depth)+.5)/depth;i,j=np.meshgrid(pos,pos,indexing='ij');diagonal=np.eye(depth)
    base=[np.ones_like(i),diagonal,(i+j)/2,abs(i-j),(i-j)**2,i*j,np.full_like(i,1/depth)]
    progress=np.log2(step/4096)
    base += [np.full_like(i,progress),progress*diagonal,progress*(i+j)/2,progress*abs(i-j)]
    if kind not in ('base','model','direction','full'):raise ValueError(kind)
    indicators=[]
    if kind in ('model','full'):indicators.append(float(model_index))
    if kind in ('direction','full'):indicators.append(float(direction_index))
    if kind=='full':indicators.append(float(model_index*direction_index))
    for indicator in indicators:
        base += [indicator*v for v in base[:7]]
    return np.stack(base,-1).reshape(depth*depth,-1)
