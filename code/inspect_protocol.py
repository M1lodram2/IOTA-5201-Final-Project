"""Record exact environment shapes and model parameter counts without training."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from integrity import validate_manifest
from train import build_model

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--configs",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    a=p.parse_args()
    validate_manifest(a.configs)
    if a.out.exists():
        raise SystemExit("Inspection output already exists")
    torch.set_num_threads(1)
    rows=[]
    for path in sorted(a.configs.glob('*.json')):
        cfg=json.loads(path.read_text())
        if cfg['seed'] != 0:
            continue
        model=build_model(cfg,'cpu')
        env=model.get_env().envs[0].unwrapped
        rows.append(dict(environment=cfg['env'],algorithm=cfg['algorithm'],variant=cfg['name'],
            observation_dim=int(env.observation_space.shape[0]),action_dim=int(env.action_space.shape[0]),
            action_low=env.action_space.low.tolist(),action_high=env.action_space.high.tolist(),
            critic_width=cfg['width'],batch_size=cfg['batch_size'],learning_rate=model.learning_rate,
            actor_parameters=sum(x.numel() for x in model.actor.parameters()),
            critic_parameters=sum(x.numel() for x in model.critic.parameters()),
            env_source_hash=hashlib.sha256(Path(__import__('inspect').getfile(type(env))).read_bytes()).hexdigest()))
        model.get_env().close()
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(dict(purpose='Architecture inspection only; no training results',
                                   configurations=rows),indent=2),encoding='utf-8')
    print(f"Recorded {len(rows)} distinct environment/variant combinations")
