"""Verify GPU checkpoints and evidence, retaining explicit full-matrix coverage."""
import argparse
import json
from pathlib import Path
import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from sb3_contrib import CrossQ
from integrity import validate_manifest, validate_provenance
from analyze import collect

if __name__ == '__main__':
    p=argparse.ArgumentParser()
    for name in ['configs','results','output']:
        p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--completed-only',action='store_true',
                   help='Verify finished jobs while explicitly recording unfinished manifest entries')
    p.add_argument("--allow-mixed-concurrency",action="store_true")
    a=p.parse_args()
    validate_manifest(a.configs)
    completed, missing = collect(a.configs,a.results,allow_mixed_concurrency=a.allow_mixed_concurrency)
    if missing and not a.completed_only:
        raise ValueError('Matrix incomplete; use --completed-only for an explicitly partial audit')
    if not completed:
        raise ValueError('No completed jobs available for checkpoint verification')
    torch.set_num_threads(1)
    checks=[]
    for source in sorted(a.configs.glob('*.json')):
        if source.stem in missing:
            continue
        cfg=json.loads(source.read_text())
        folder=a.results/source.stem
        status=json.loads((folder/'status.json').read_text())
        if status != dict(status='complete',steps=cfg['steps']):
            raise ValueError(f'Incomplete run: {folder}')
        if cfg!=json.loads((folder/'config.json').read_text()):
            raise ValueError(f'Config mismatch: {folder}')
        runtime=validate_provenance(folder)
        assert runtime['device']=='cuda'
        rows=[json.loads(x) for x in (folder/'evaluations.jsonl').read_text().splitlines()]
        assert rows[-1]['step']==cfg['steps']
        assert rows[-1]['updates']==(cfg['steps']-cfg['learning_starts'])*cfg['utd']
        assert all(len(row['returns'])==cfg['eval_episodes'] and np.isfinite(row['returns']).all() for row in rows)
        cls=SAC if cfg['algorithm']=='sac' else CrossQ
        model=cls.load(folder/'model.zip',device='cuda')
        assert model.num_timesteps==cfg['steps']
        assert model._n_updates==rows[-1]['updates']
        counts=json.loads((folder/'parameters.json').read_text())
        assert counts['actor']==sum(v.numel() for v in model.actor.parameters())
        assert counts['critic']==sum(v.numel() for v in model.critic.parameters())
        assert all(torch.isfinite(v).all() for v in model.policy.state_dict().values())
        env=gym.make(cfg['env'])
        obs,_=env.reset(seed=100_000+cfg['seed']*100)
        action,_=model.predict(obs,deterministic=True)
        assert np.isfinite(action).all() and env.action_space.contains(action)
        env.close()
        checks.append(dict(run=source.stem,checkpoint_device=str(model.device),updates=model._n_updates,
                           finite_weights=True,valid_action=True,execution_workers=runtime['execution_workers']))
        del model
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('x',encoding='utf-8') as f:
        json.dump(dict(purpose='GPU functional verification, not learning conclusions',
                       full_matrix_complete=not missing,unfinished=missing,runs=checks),f,indent=2)
    print(f'Verified {len(checks)} GPU checkpoints and complete run endpoints')
