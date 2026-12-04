"""Predefined seed-level A/B contrasts; no hypothesis selection from results."""
import numpy as np


def describe(values):
    a=np.asarray(values,dtype=float)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError('A contrast requires three finite training-seed values')
    return dict(by_seed={str(k):float(v) for k,v in enumerate(a)},
                mean=float(a.mean()),sd=float(a.std(ddof=1)))


def factorial_effects(runs):
    data={}
    for run in runs:
        c=run['config']
        key=(c['group'],c['env'],c['name'],c['seed'])
        if key in data:
            raise ValueError(f'Duplicate training replicate: {key}')
        data[key]=run
    def score(group,env,name,seed,metric):
        try:
            return data[group,env,name,seed][metric]
        except KeyError as error:
            raise ValueError(f'Missing contrast input: {group}/{env}/{name}/{seed}/{metric}') from error
    output={'A':{},'B':{}}
    for group in output:
        source_group='main_A' if group=='A' else 'B'
        environments=sorted({key[1] for key in data if key[0]==source_group})
        for env in environments:
            output[group][env]={}
            for metric in ['final','auc']:
                if group=='A':
                    values={alg:[score(source_group,env,f'{alg}_w1024',s,metric)-score(source_group,env,f'{alg}_w256',s,metric)
                                 for s in [0,1,2]] for alg in ['sac','crossq']}
                    result={alg+'_width_effect':describe(v) for alg,v in values.items()}
                    result['interaction']=describe(np.subtract(values['crossq'],values['sac']))
                else:
                    values={norm:[score('B',env,f'{norm}_b32',s,metric)-score('B',env,f'{norm}_b256',s,metric)
                                  for s in [0,1,2]] for norm in ['joint_bn','separate_bn','layer']}
                    result={norm+'_batch32_minus256':describe(v) for norm,v in values.items()}
                    for norm in ['separate_bn','layer']:
                        result[norm+'_interaction_vs_joint_bn']=describe(np.subtract(values[norm],values['joint_bn']))
                output[group][env][metric]=result
    return output
