"""Freeze main reproduction/A matrix and critic-normalization/B matrix."""
import json
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
base = dict(steps=300_000, learning_starts=5_000, eval_freq=10_000, eval_episodes=10,
            batch_size=256, utd=1, norm="brn", gamma=0.99, tau=0.005,
            buffer_size=1_000_000, actor_width=256, renorm_warmup_steps=100_000,
            norm_eps=0.001, bn_momentum=0.01, entropy="auto")
variants = [(f"{a}_w{w}", dict(algorithm=a, width=w))
            for a in ["sac", "crossq"] for w in [256, 1024]]
variants += [("sac_w256_utd4", dict(algorithm="sac", width=256, utd=4))]
jobs = []
for env in ["Hopper-v4", "Walker2d-v4"]:
    for name, extra in variants:
        for seed in [0, 1, 2]:
            jobs.append(dict(base, **dict(extra, env=env, seed=seed, group="main_A", name=name)))
for norm in ["joint_bn", "separate_bn", "layer"]:
    for batch in [256, 32]:
        for seed in [0, 1, 2]:
            extra = dict(algorithm="crossq", width=1024, norm=norm, batch_size=batch,
                         env="Hopper-v4", seed=seed, group="B", name=f"{norm}_b{batch}")
            jobs.append({**base, **extra})
for cfg in jobs:
    cfg.update(learning_rate=1e-3,
               adam_beta1=0.9 if cfg["algorithm"] == "sac" else 0.5,
               adam_beta2=0.999, policy_delay=1 if cfg["algorithm"] == "sac" else 3)
if __name__ == "__main__":
    directory = ROOT / "configs" / "full"
    directory.mkdir(parents=True, exist_ok=True)
    for cfg in jobs:
        stem = f'{cfg["env"]}_{cfg["name"]}_s{cfg["seed"]}'
        path = directory / f"{stem}.json"
        content = json.dumps(cfg, indent=2) + "\n"
        if path.exists():
            if path.read_text(encoding="utf-8") != content:
                raise RuntimeError(f"Refusing to modify frozen config: {path}")
            continue
        # Keep the checked-in byte format on every platform so its hash is stable.
        with path.open("x", encoding="utf-8", newline="\r\n") as file:
            file.write(content)
    print(f"Frozen {len(jobs)} configurations")
    manifest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(directory.glob('*.json'))}
    if len(manifest) != len(jobs):
        raise RuntimeError("Unexpected extra configurations in frozen directory")
    manifest_path = directory.parent / "manifest.json"
    if manifest_path.exists():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            raise RuntimeError("Refusing to replace an inconsistent existing manifest")
    else:
        with manifest_path.open("x", encoding="utf-8", newline="\r\n") as file:
            json.dump(manifest, file, indent=2)
