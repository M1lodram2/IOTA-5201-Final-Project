"""Run one immutable configuration, with held-out deterministic evaluation."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import random
import subprocess
import time
import traceback

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3 import SAC
from sb3_contrib import CrossQ
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.logger import configure
from variants import AblationPolicy


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def rng_state():
    return (random.getstate(), np.random.get_state(), torch.get_rng_state(),
            torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)


def restore_rng(state):
    random.setstate(state[0]); np.random.set_state(state[1]); torch.set_rng_state(state[2])
    if state[3] is not None:
        torch.cuda.set_rng_state_all(state[3])


class Evaluation(BaseCallback):
    def __init__(self, cfg, out):
        super().__init__()
        self.cfg, self.out = cfg, out
        self.env = gym.make(cfg["env"])
        self.eval_seconds = 0.
        self.rows = []

    def _on_training_start(self):
        self.start = time.perf_counter()
        self.evaluate()

    def _on_step(self):
        if (self.num_timesteps % self.cfg["eval_freq"] == 0
                and self.num_timesteps < self.cfg["steps"]):
            self.evaluate()
        return True

    def _on_training_end(self):
        if self.rows[-1]["step"] != self.num_timesteps:
            self.evaluate()
        self.env.close()

    def evaluate(self):
        if self.model.device.type == "cuda":
            torch.cuda.synchronize()
        before = time.perf_counter()
        state = rng_state()
        old_mode = self.model.policy.training
        self.model.policy.set_training_mode(False)
        returns = []
        try:
            for ep in range(self.cfg["eval_episodes"]):
                obs, _ = self.env.reset(seed=100_000 + self.cfg["seed"] * 100 + ep)
                total = 0.
                for _ in range(self.env.spec.max_episode_steps):
                    action, _ = self.model.predict(obs, deterministic=True)
                    obs, reward, terminated, truncated, _ = self.env.step(action)
                    total += float(reward)
                    if terminated or truncated:
                        break
                returns.append(total)
            diagnostic = {}
            if self.model.replay_buffer.size() >= self.cfg["batch_size"]:
                batch = self.model.replay_buffer.sample(self.cfg["batch_size"])
                with torch.no_grad():
                    q = torch.cat(self.model.critic(batch.observations, batch.actions), dim=1)
                diagnostic = {"q_mean": q.mean().item(), "q_abs_max": q.abs().max().item()}
                if not torch.isfinite(q).all():
                    raise FloatingPointError("Nonfinite critic diagnostic")
            row = {"step": self.num_timesteps, "updates": self.model._n_updates,
                   "train_seconds": before - self.start - self.eval_seconds,
                   "wall_seconds": before - self.start, "returns": returns,
                   "return_mean": float(np.mean(returns)), **diagnostic}
            if not np.isfinite(returns).all():
                raise FloatingPointError("Nonfinite evaluation return")
            self.rows.append(row)
            with (self.out / "evaluations.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
        finally:
            self.model.policy.set_training_mode(old_mode)
            restore_rng(state)
            self.eval_seconds += time.perf_counter() - before


def build_model(cfg, device):
    policy_kwargs = dict(net_arch=dict(pi=[cfg.get("actor_width",256)] * 2, qf=[cfg["width"]] * 2),
        optimizer_kwargs=dict(betas=(cfg.get("adam_beta1", 0.9 if cfg["algorithm"]=="sac" else 0.5), cfg.get("adam_beta2",0.999))))
    kwargs = dict(env=cfg["env"], learning_rate=cfg.get("learning_rate",1e-3), buffer_size=cfg.get("buffer_size",1_000_000),
                  learning_starts=cfg["learning_starts"], batch_size=cfg["batch_size"],
                  train_freq=1, gradient_steps=cfg["utd"], gamma=cfg.get("gamma",0.99), ent_coef=cfg.get("entropy","auto"),
                  seed=cfg["seed"], device=device, verbose=0)
    if cfg["algorithm"] == "sac":
        return SAC("MlpPolicy", policy_kwargs=policy_kwargs, tau=cfg.get("tau",0.005), **kwargs)
    policy_kwargs.update(renorm_warmup_steps=cfg.get("renorm_warmup_steps",100_000),
                         batch_norm_eps=cfg.get("norm_eps",0.001), batch_norm_momentum=cfg.get("bn_momentum",0.01))
    policy_kwargs["critic_norm"] = cfg["norm"]
    return CrossQ(AblationPolicy, policy_kwargs=policy_kwargs, policy_delay=cfg.get("policy_delay",3), **kwargs)


def run(cfg, out, device):
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "config.json", cfg)
    model, callback = None, None
    try:
        torch.set_num_threads(1)
        torch.backends.cudnn.benchmark = False
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA explicitly requested but unavailable")
        packages = {p: importlib.metadata.version(p) for p in
                    ["torch", "stable-baselines3", "sb3-contrib", "gymnasium", "mujoco", "numpy"]}
        sources = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                   for p in Path(__file__).parent.glob("*.py")}
        write_json(out / "provenance.json", dict(packages=packages, sources=sources,
            platform=platform.platform(), python=platform.python_version(), device=device,
            execution_workers=int(os.environ.get('IOTA_EXECUTION_WORKERS','1')),
            cuda=torch.version.cuda, gpu=torch.cuda.get_device_name() if device == "cuda" else None))
        model = build_model(cfg, device)
        model.set_logger(configure(str(out), ["csv"]))
        write_json(out / "parameters.json", {k: sum(p.numel() for p in getattr(model, k).parameters())
                                           for k in ["actor", "critic"]})
        callback = Evaluation(cfg, out)
        model.learn(cfg["steps"], callback=callback, log_interval=20)
        model.save(out / "model")
        write_json(out / "status.json", {"status": "complete", "steps": model.num_timesteps})
    except BaseException as e:
        write_json(out / "status.json", {"status": "failed", "error": repr(e),
                                        "traceback": traceback.format_exc()})
        raise
    finally:
        if callback is not None:
            callback.env.close()
        if model is not None:
            model.get_env().close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    run(json.loads(args.config.read_text(encoding="utf-8")), args.out, args.device)
