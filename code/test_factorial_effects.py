"""Analytical fixtures remain synthetic and never enter experiment results."""
import copy
import pytest
from factorial_effects import factorial_effects


def example_runs():
    runs=[]
    for seed in [0,1,2]:
        # SAC gains 10; CrossQ gains 30: interaction 20 for each seed.
        a={'sac_w256':100,'sac_w1024':110,'crossq_w256':200,'crossq_w1024':230}
        # Small-batch losses are 40, 80, 10 for joint, separate, layer.
        b={'joint_bn_b256':200,'joint_bn_b32':160,'separate_bn_b256':180,
           'separate_bn_b32':100,'layer_b256':100,'layer_b32':90}
        for group,names in [('main_A',a),('B',b)]:
            for name,score in names.items():
                runs.append(dict(config=dict(group=group,env='synthetic',name=name,seed=seed),
                                 final=score+seed,auc=2*(score+seed)))
    return runs


def test_known_factorial_contrasts_and_order_invariance():
    runs=example_runs()
    effects=factorial_effects(runs)
    assert effects==factorial_effects(runs[::-1])
    assert effects['A']['synthetic']['final']['interaction']['mean']==20
    assert effects['A']['synthetic']['auc']['interaction']['mean']==40
    assert effects['B']['synthetic']['final']['separate_bn_interaction_vs_joint_bn']['mean']==-40
    assert effects['B']['synthetic']['final']['layer_interaction_vs_joint_bn']['mean']==30


def test_common_seed_offset_cancels():
    runs=example_runs()
    shifted=copy.deepcopy(runs)
    for r in shifted:
        for metric in ['final','auc']:
            r[metric] += [1000,-500,777][r['config']['seed']]
    assert factorial_effects(shifted)==factorial_effects(runs)


def test_missing_or_duplicate_replicate_rejected():
    runs=example_runs()
    with pytest.raises(ValueError,match='Missing contrast'):
        factorial_effects(runs[:-1])
    with pytest.raises(ValueError,match='Duplicate'):
        factorial_effects(runs+[runs[0]])
