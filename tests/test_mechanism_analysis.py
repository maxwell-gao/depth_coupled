"""Check factorial contrasts and lack of held-out target leakage."""
import importlib.util
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('mechanism_analysis',Path(__file__).parents[1]/'scripts/mechanism/analyze.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def test_direction_magnitudes_are_diagonal_congruence():
    g=np.array([[2.,.5],[.5,1.]])
    r={'geometry':{'0_adam_0':{'local_grams':[g.tolist()]*3}}}
    got=m.gram(r,0,'adam',0,norms=[.2,.3])
    expected=np.diag([2,3])@g@np.diag([2,3]);expected*=2/np.trace(expected)
    assert np.allclose(got,expected)


def test_factorial_identity_has_zero_drift():
    depth=4;g=np.eye(depth)+np.ones((depth,depth));geometry={}
    for model in (0,1):
        for family in ('adam','sgd','random0','random1'):
            for source in ((0,1) if family in ('adam','sgd') else (0,)):
                geometry[f'{model}_{family}_{source}']={'local_grams':[g.tolist()]*3,'fixed_grams':[g.tolist()]*3}
    readout={'readout_covariance':g.tolist(),'probability_error_gram':g.tolist()}
    r={'document':{'sha256':'doc','direction_seed':2991},'geometry':geometry,'readouts':{f'{i}_{j}':readout for i in (0,1) for j in (0,1)},'representations':[{'cka_distance':0}]*depth,'interactions':{str(i):[{'mixed_energy_ratio':.1}]*6 for i in (0,1)}}
    meta={'2991':{f:{'norms':[.1]*depth} for f in ('adam','sgd')}}
    q={'arguments':{'depth':depth,'seed':11},'direction_metadata':[meta,meta],'records':[r]}
    row=m.build_rows(q)[0]
    for field in ('local_adam_drift','local_adam_direction_effect','local_adam_model_effect','local_adam_direction_minus_model_0','local_adam_direction_minus_model_1','fixed_adam_raw_drift','scalar_mode_drift'):
        assert abs(row[field])<1e-12


def test_drift_predictions_do_not_use_held_out_targets():
    train=[{'depth':d,'local_adam_raw_drift':.1*d/24,'representation_cka_distance':d/100,'scalar_matrix_drift':d/80} for d in (8,16,8,16)]
    test=[{'depth':24,'local_adam_raw_drift':.99,'representation_cka_distance':.24,'scalar_matrix_drift':.3}]
    first=m.scalar_ridge(train,test,'representation');test[0]['local_adam_raw_drift']=0
    assert first==m.scalar_ridge(train,test,'representation')
