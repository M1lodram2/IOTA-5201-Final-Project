"""Validate complete seed coverage before deriving publication figures/tables."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
from integrity import validate_manifest, validate_provenance
from factorial_effects import factorial_effects
from plot_results import plot_group
from export_tables import export_tables


def collect(configs, results, *, allow_mixed_concurrency=False):
    validate_manifest(configs)
    runs, missing = [], []
    hardware = None
    condition_workers = {}
    for source in sorted(configs.glob("*.json")):
        cfg = json.loads(source.read_text(encoding="utf-8"))
        directory = results / source.stem
        status = directory / "status.json"
        if not status.exists() or json.loads(status.read_text())["status"] != "complete":
            missing.append(source.stem)
            continue
        if json.loads(status.read_text())["steps"] != cfg["steps"]:
            raise ValueError(f"Final training budget mismatch: {directory}")
        if json.loads((directory / "config.json").read_text()) != cfg:
            raise ValueError(f"Configuration mismatch: {directory}")
        current = validate_provenance(directory)
        parameters = json.loads((directory / 'parameters.json').read_text())
        if set(parameters) != {'actor','critic'} or any(
                type(value) is not int or value <= 0 for value in parameters.values()):
            raise ValueError(f'Invalid parameter counts: {directory}')
        workers = current['execution_workers']
        if type(workers) is not int or workers < 1:
            raise ValueError(f'Invalid execution worker count: {directory}')
        condition = tuple(cfg.get(k, source.stem) for k in ['group','env','name'])
        if condition in condition_workers and condition_workers[condition] != workers:
            raise ValueError(f'Condition mixes queue limits across seeds: {condition}')
        condition_workers[condition] = workers
        comparable = {k:v for k,v in current.items()
                      if not (allow_mixed_concurrency and k=='execution_workers')}
        if hardware is not None and hardware != comparable:
            raise ValueError("Mixed hardware/software provenance in experiment matrix")
        hardware = comparable
        rows = [json.loads(line) for line in (directory / "evaluations.jsonl").read_text().splitlines()]
        expected = list(range(0, cfg["steps"] + 1, cfg["eval_freq"]))
        if expected[-1] != cfg["steps"]:
            expected.append(cfg["steps"])
        if [r["step"] for r in rows] != expected:
            raise ValueError(f"Incomplete/duplicated evaluation grid: {directory}")
        if any(len(r["returns"]) != cfg["eval_episodes"] for r in rows):
            raise ValueError(f"Episode count mismatch: {directory}")
        raw = np.asarray([r["returns"] for r in rows], dtype=float)
        y = raw.mean(axis=1)
        if not np.isfinite(raw).all() or not np.allclose(y, [r["return_mean"] for r in rows], rtol=1e-10, atol=1e-8):
            raise ValueError(f"Raw returns disagree with cached means: {directory}")
        for row in rows:
            # Intermediate callbacks precede insertion of the current transition.
            inserted = row['step'] if row['step'] == cfg['steps'] else max(0,row['step']-1)
            replay_size = min(cfg['buffer_size'], inserted)
            if replay_size >= cfg['batch_size']:
                keys = ['q_mean', 'q_abs_max']
                if any(key not in row for key in keys):
                    raise ValueError(f"Missing Q diagnostic at {row['step']}: {directory}")
                q = np.asarray([row[key] for key in keys], dtype=float)
                if not np.isfinite(q).all():
                    raise ValueError(f"Nonfinite Q diagnostic at {row['step']}: {directory}")
        for key in ["train_seconds", "wall_seconds"]:
            times = np.array([r[key] for r in rows])
            if not np.isfinite(times).all() or (times < 0).any() or (np.diff(times) < 0).any():
                raise ValueError(f"Invalid timing: {directory}")
        if rows[-1]["updates"] != (cfg["steps"] - cfg["learning_starts"]) * cfg["utd"]:
            raise ValueError(f"Final update count mismatch: {directory}")
        if not np.isfinite(y).all():
            raise ValueError(f"Nonfinite curve: {directory}")
        runs.append(dict(config=cfg, rows=rows, final=float(y[-1]),
                         auc=float(np.trapezoid(y, expected) / cfg["steps"]),
                         train_seconds=rows[-1]["train_seconds"],parameters=parameters,execution_workers=workers))
    return runs, missing


def analyze(configs, results, output, *, allow_mixed_concurrency=False):
    output.mkdir(parents=True, exist_ok=False)
    runs, missing = collect(configs, results, allow_mixed_concurrency=allow_mixed_concurrency)
    (output / "coverage.json").write_text(json.dumps(dict(complete=len(runs), missing=missing), indent=2))
    if missing or not runs:
        raise RuntimeError("Full matrix incomplete. Coverage saved; no final results generated.")
    groups = {}
    for run in runs:
        c = run["config"]
        groups.setdefault((c["group"], c["env"], c["name"]), []).append(run)
    summaries = []
    for (group, env, name), values in groups.items():
        if sorted(r["config"]["seed"] for r in values) != [0, 1, 2]:
            raise ValueError("Exactly the three preregistered seeds are required")
        worker_counts = sorted({r['execution_workers'] for r in values})
        if len(worker_counts) != 1:
            raise ValueError(f'Condition mixes queue limits across seeds: {group}/{env}/{name}')
        summary = dict(group=group, env=env, name=name, execution_workers=worker_counts[0])
        if any(r['parameters'] != values[0]['parameters'] for r in values):
            raise ValueError(f'Parameter counts differ across seeds: {group}/{env}/{name}')
        summary.update(actor_parameters=values[0]['parameters']['actor'],
                       online_critic_parameters=values[0]['parameters']['critic'])
        for metric in ["final", "auc", "train_seconds"]:
            a = np.array([r[metric] for r in values])
            summary[metric + "_mean"] = float(a.mean())
            summary[metric + "_sd"] = float(a.std(ddof=1))
            summary[metric + "_by_seed"] = {str(r["config"]["seed"]): r[metric] for r in values}
        summaries.append(summary)
    (output / "execution_settings.json").write_text(json.dumps(dict(
        allow_mixed_concurrency=allow_mixed_concurrency,
        queue_limits=sorted({r['execution_workers'] for r in runs}),
        condition_queue_limits={f"{s['group']}/{s['env']}/{s['name']}":s['execution_workers'] for s in summaries},
        timing_scope='Recorded execution conditions; no cross-concurrency algorithm speedup inference'), indent=2))
    (output / "summary.json").write_text(json.dumps(summaries, indent=2))
    effects = factorial_effects(runs)
    (output / "factorial_effects.json").write_text(json.dumps(effects, indent=2))
    export_tables(runs, summaries, effects, output)
    for group, env in sorted({(g,e) for g,e,n in groups}):
        conditions = {name: values for (g,e,name), values in sorted(groups.items())
                      if (g,e) == (group,env)}
        plot_group(group, env, conditions, output)
    # Paired difference-in-differences estimates width interaction, not a BN mechanism.
    interactions = {}
    for env in sorted({r["config"]["env"] for r in runs if r["config"]["group"]=="main_A"}):
        paired = []
        for seed in [0,1,2]:
            data = {r["config"]["name"]: r["auc"] for r in runs
                    if r["config"]["env"]==env and r["config"]["seed"]==seed and r["config"]["group"]=="main_A"}
            paired.append((data["crossq_w1024"]-data["crossq_w256"])-(data["sac_w1024"]-data["sac_w256"]))
        interactions[env] = dict(by_seed=paired, mean=float(np.mean(paired)), sd=float(np.std(paired,ddof=1)))
    (output / "width_interaction.json").write_text(json.dumps(interactions, indent=2))


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    for flag in ["configs", "results", "output"]:
        p.add_argument("--"+flag, type=Path, required=True)
    p.add_argument("--allow-mixed-concurrency", action="store_true")
    a=p.parse_args()
    analyze(a.configs, a.results, a.output, allow_mixed_concurrency=a.allow_mixed_concurrency)
