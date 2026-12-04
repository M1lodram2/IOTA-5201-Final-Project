"""Fail-closed tests use synthetic fixtures confined to pytest temp directories."""
import hashlib
import json
from pathlib import Path
import pytest
from analyze import collect, analyze
from integrity import validate_manifest

def fixture(tmp_path):
    configs=tmp_path/'configs'/'full'; configs.mkdir(parents=True)
    cfg=dict(steps=10,eval_freq=10,eval_episodes=2,learning_starts=0,utd=1,
             batch_size=2,buffer_size=100)
    (configs/'run.json').write_text(json.dumps(cfg))
    (configs.parent/'manifest.json').write_text(json.dumps({'run.json':hashlib.sha256((configs/'run.json').read_bytes()).hexdigest()}))
    run=tmp_path/'results'/'run'; run.mkdir(parents=True)
    (run/'config.json').write_text(json.dumps(cfg))
    (run/'status.json').write_text(json.dumps(dict(status='complete',steps=10)))
    (run/'parameters.json').write_text(json.dumps(dict(actor=10,critic=20)))
    hashes={n:hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest() for n in ['train.py','variants.py']}
    (run/'provenance.json').write_text(json.dumps(dict(sources=hashes,packages={},device='cpu',cuda=None,gpu=None)))
    rows=[dict(step=s,updates=s,returns=[1,3],return_mean=2,train_seconds=s,wall_seconds=s) for s in [0,10]]
    rows[-1].update(q_mean=1.,q_abs_max=2.)
    return configs,run,rows

@pytest.mark.parametrize('fault',['mean','nan','timing','updates','status','source','missing_q','nan_q','parameters'])
def test_reject_corrupt_evidence(tmp_path,fault):
    configs,run,rows=fixture(tmp_path)
    if fault=='mean': rows[1]['return_mean']=999
    if fault=='nan': rows[1]['returns'][0]=float('nan')
    if fault=='timing': rows[1]['train_seconds']=-1
    if fault=='updates': rows[1]['updates']=9
    if fault=='missing_q': rows[1].pop('q_mean')
    if fault=='nan_q': rows[1]['q_abs_max']=float('nan')
    if fault=='parameters': (run/'parameters.json').write_text(json.dumps(dict(actor=10,critic=-1)))
    if fault=='status': (run/'status.json').write_text(json.dumps(dict(status='complete',steps=9)))
    if fault=='source':
        prov=json.loads((run/'provenance.json').read_text()); prov['sources']['train.py']='old'
        (run/'provenance.json').write_text(json.dumps(prov))
    (run/'evaluations.jsonl').write_text('\n'.join(map(json.dumps,rows)))
    with pytest.raises(ValueError): collect(configs,run.parent)

def test_missing_config_rejected(tmp_path):
    configs,run,rows=fixture(tmp_path)
    (configs/'run.json').unlink()
    with pytest.raises(ValueError): validate_manifest(configs)

def test_existing_analysis_not_reused(tmp_path):
    configs,run,rows=fixture(tmp_path)
    out=tmp_path/'existing'; out.mkdir()
    with pytest.raises(FileExistsError): analyze(configs,run.parent,out)


def test_mixed_concurrency_opt_in_preserves_other_guards(tmp_path):
    import shutil
    configs,run,rows=fixture(tmp_path)
    (run/'evaluations.jsonl').write_text('\n'.join(map(json.dumps,rows)))
    other=run.parent/'other'; shutil.copytree(run,other)
    shutil.copyfile(configs/'run.json',configs/'other.json')
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in configs.glob('*.json')}
    (configs.parent/'manifest.json').write_text(json.dumps(manifest))
    for directory,workers in [(run,3),(other,6)]:
        prov=json.loads((directory/'provenance.json').read_text())
        prov['execution_workers']=workers
        (directory/'provenance.json').write_text(json.dumps(prov))
    with pytest.raises(ValueError,match='Mixed hardware/software'):
        collect(configs,run.parent)
    accepted,missing=collect(configs,run.parent,allow_mixed_concurrency=True)
    assert not missing and sorted(r['execution_workers'] for r in accepted)==[3,6]
    prov=json.loads((other/'provenance.json').read_text())
    prov['packages']={'different':'runtime'}
    (other/'provenance.json').write_text(json.dumps(prov))
    with pytest.raises(ValueError,match='Mixed hardware/software'):
        collect(configs,run.parent,allow_mixed_concurrency=True)


def test_mixed_concurrency_rejects_one_condition_seed_mix(tmp_path):
    import shutil
    configs,run,rows=fixture(tmp_path)
    (run/'evaluations.jsonl').write_text('\n'.join(map(json.dumps,rows)))
    other=run.parent/'other'; shutil.copytree(run,other)
    cfg=json.loads((configs/'run.json').read_text())
    cfg.update(group='main_A',env='fixture',name='same_condition')
    for name,directory,workers in [('run',run,3),('other',other,6)]:
        (configs/f'{name}.json').write_text(json.dumps(cfg))
        (directory/'config.json').write_text(json.dumps(cfg))
        prov=json.loads((directory/'provenance.json').read_text())
        prov['execution_workers']=workers
        (directory/'provenance.json').write_text(json.dumps(prov))
    (configs.parent/'manifest.json').write_text(json.dumps({
        p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in configs.glob('*.json')}))
    with pytest.raises(ValueError,match='Condition mixes queue limits'):
        collect(configs,run.parent,allow_mixed_concurrency=True)
