"""Check that predictor features do not read targets and budgets match."""
import copy
import numpy as np
from depthresearch.optimizer_study.predict import features,native_target,CANDIDATES,BASELINES


def fixture():
    length=4;cov=np.eye(length)+np.ones((length,length))
    readout={'readout_covariance':cov.tolist(),'readout_nll':[3.,2.,1.5,1.],'vector_second_moment':(cov*.2).tolist(),'vector_covariance':(cov*.1).tolist()}
    controls={'gradient_norms':[1.]*(length+1),'update_norms':[.2]*(length+1),'weight_spectra':[{'hill_alpha':2.,'effective_rank':3.,'top_share':.5,'frobenius_squared':4.}]*(length+1),'sampled_fisher_trace_draws':[[.1]*(length+1)]*4}
    probe={'controls':[{'4991':controls}]*2,'checkpoints':[{'sha256':'a'},{'sha256':'b'}],'direction_metadata':[{'4991':{'native':{'natural_norms':[.1,.2,.3,.4,.5]}}}]*2}
    record={'readouts':[readout]*2,'direction_seed':4991,'document':{'sha256':'doc'},'geometry':{'0_native_0':{'native_metric_grams':[np.eye(length+1).tolist()]*3,'common_metric_grams':[np.eye(length+1).tolist()]*3}}}
    return probe,record


def test_equal_scalar_vector_dimension_and_target_independence():
    probe,r=fixture();changed=copy.deepcopy(r);changed['geometry']={'unreadable':None}
    for method in BASELINES+CANDIDATES:
        assert np.array_equal(features(probe,r,0,method),features(probe,changed,0,method))
    for prefix in ('position','controls'):
        assert features(probe,r,0,prefix+'_scalar').shape==features(probe,r,0,prefix+'_vector').shape
    assert np.array_equal(features(probe,r,0,'controls_vector',True),features(probe,r,0,'controls_vector',True))


def test_natural_target_congruence_and_embedding_share():
    probe,r=fixture();target,share=native_target(probe,r,0,'natural_native')
    expected=np.diag([4.,9.,16.,25.]);expected*=4/np.trace(expected)
    assert np.allclose(target,expected)
    assert np.isclose(share,1/55)


def test_incomplete_or_forbidden_roles_are_refused(tmp_path):
    import json
    import pytest
    from depthresearch.optimizer_study.analysis_io import load_grid
    p=tmp_path/'manifest.json';p.write_text('[]')
    with pytest.raises(ValueError,match='Incomplete grid'):load_grid(p,('fit','selection'))
    p.write_text(json.dumps([{'role':'final','path':'must_not_be_opened.json'}]))
    with pytest.raises(ValueError,match='forbidden role'):load_grid(p,('fit','selection'))
