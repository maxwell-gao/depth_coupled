"""Check moment identities and paired uncertainty for descriptive reports."""
import numpy as np
from depthresearch.optimizer_study.reporting.readouts import moments,paired_interval


def test_moment_identity_is_not_a_fitted_scaling_result():
    rng=np.random.default_rng(44);errors=rng.normal(size=(19,5));matrix=errors.T@errors/len(errors)
    result=moments(matrix)
    assert np.isclose(result['mean_error_second_moment'],np.mean(errors.mean(1)**2))
    order=[3,0,4,2,1];permuted=moments(matrix[np.ix_(order,order)])
    for name,value in result.items():assert np.isclose(value,permuted[name])


def test_paired_zero_and_constant_differences():
    zero=paired_interval(np.zeros((3,16)));constant=paired_interval(np.full((3,16),.25))
    assert zero['lower']==zero['upper']==zero['mean']==0
    assert constant['lower']==constant['upper']==constant['mean']==.25


def test_direction_repeats_are_not_counted_as_readout_samples():
    from depthresearch.optimizer_study.reporting.readouts import describe
    probes=[]
    for depth in (8,16,24):
        for seed in (11,22,33):
            for step in (16384,32768):
                readout={'readout_nll':[2.]*depth,'readout_covariance':np.eye(depth).tolist(),
                         'vector_second_moment':np.eye(depth).tolist(),'vector_covariance':np.eye(depth).tolist(),
                         'final_nll':2.-step/32768}
                records=[{'document':{'sha256':'same-article'},'direction_seed':ds,'readouts':[readout,readout]} for ds in (4991,5991)]
                probes.append({'role':'final','depth':depth,'seed':seed,'step':step,'records':records})
    result=describe(probes)
    assert len(result['rows'])==36
    assert all(r['metrics']['final_nll']['mean']==0 for r in result['optimizer_contrasts'])
    assert all(r['metrics']['final_nll']['mean']==-.5 for r in result['checkpoint_changes'])
