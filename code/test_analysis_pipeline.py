"""End-to-end export test. All fabricated evidence stays in pytest temp files."""
import csv
import hashlib
import json
import shutil
from pathlib import Path
import numpy as np
import pytest
from analyze import analyze
import plot_results


@pytest.mark.parametrize("mixed",[False,True])
def test_complete_matrix_exports_from_raw_episodes(tmp_path, monkeypatch, mixed):
    root = Path(__file__).resolve().parents[1]
    configs = tmp_path/'configs'
    shutil.copytree(root/'configs'/'full', configs/'full')
    shutil.copyfile(root/'configs'/'manifest.json', configs/'manifest.json')
    results = tmp_path/'SYNTHETIC_TEST_INPUT'
    hashes = {n:hashlib.sha256((root/'code'/n).read_bytes()).hexdigest()
              for n in ['train.py','variants.py']}
    expected = {}
    for index, path in enumerate(sorted((configs/'full').glob('*.json'))):
        cfg = json.loads(path.read_text())
        directory = results/path.stem
        directory.mkdir(parents=True)
        (directory/'config.json').write_text(json.dumps(cfg))
        (directory/'status.json').write_text(json.dumps(dict(status='complete',steps=cfg['steps'])))
        (directory/'parameters.json').write_text(json.dumps(dict(actor=100,critic=cfg['width']**2)))
        (directory/'provenance.json').write_text(json.dumps(dict(
            sources=hashes,packages={'fixture':'SYNTHETIC'},device='cpu',cuda=None,gpu=None,
            execution_workers=6 if mixed and cfg['env']=='Walker2d-v4' else 3)))
        rows = []
        # A known linear curve makes its full-horizon average independently computable.
        for step in range(0, cfg['steps']+1, cfg['eval_freq']):
            mean = 10*index + step/1000
            returns = [mean+i-4.5 for i in range(10)]
            rows.append(dict(step=step,updates=max(0,step-cfg['learning_starts'])*cfg['utd'],
                             returns=returns,return_mean=mean,train_seconds=step*.01,
                             wall_seconds=step*.011,**({} if step==0 else
                             dict(q_mean=step/1000+index,q_abs_max=step/500+2*index))))
        (directory/'evaluations.jsonl').write_text('\n'.join(map(json.dumps,rows)))
        expected[cfg['group'],cfg['env'],cfg['name'],str(cfg['seed'])] = (10*index+300,10*index+150)
    original_save = plot_results.save_figure
    def marked_save(fig, path):
        fig.text(.5,.46,'SYNTHETIC LAYOUT TEST',ha='center',va='center',
                 fontsize=24,color='red',alpha=.20,rotation=15)
        original_save(fig,path)
    monkeypatch.setattr(plot_results,'save_figure',marked_save)
    output = tmp_path/'SYNTHETIC_TEST_OUTPUT'
    analyze(configs/'full',results,output,allow_mixed_concurrency=mixed)
    with (output/'per_seed.csv').open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows)==48
    for row in rows:
        endpoint,auc = expected[row['group'],row['environment'],row['condition'],row['seed']]
        assert float(row['final_return'])==endpoint
        assert np.isclose(float(row['normalized_auc']),auc)
        assert int(row['actor_parameters'])==100
        assert int(row['execution_workers'])==(6 if mixed and row['environment']=='Walker2d-v4' else 3)
    assert len(list(output.glob('*.pdf')))==6
    assert len(list(output.glob('*.svg')))==6
    assert len(list(output.glob('*.png')))==6
    summaries = json.loads((output/'summary.json').read_text())
    assert len(summaries)==16
    for row in summaries:
        values = list(row['final_by_seed'].values())
        assert np.isclose(row['final_sd'],np.std(values,ddof=1))
        assert row['online_critic_parameters'] in [256**2,1024**2]
    coverage = json.loads((output/'coverage.json').read_text())
    assert coverage == {'complete':48,'missing':[]}

    execution=json.loads((output/'execution_settings.json').read_text())
    assert execution['queue_limits']==([3,6] if mixed else [3])
    assert execution['allow_mixed_concurrency']==mixed
