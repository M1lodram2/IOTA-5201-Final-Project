"""Bounded experiment queue; per-run timing records the selected concurrency."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import os
from concurrent.futures import ThreadPoolExecutor
from integrity import validate_manifest, validate_provenance

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--configs", type=Path, required=True)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    p.add_argument("--workers", type=int, choices=[1,2,3,4,5,6], default=1)
    p.add_argument("--allow-concurrency-change", action="store_true",
                   help="Resume completed runs from another queue limit; preserve their provenance")
    p.add_argument("--ready-file", type=Path)
    p.add_argument("--launch-token")
    args = p.parse_args()
    if bool(args.ready_file) != bool(args.launch_token):
        p.error('--ready-file and --launch-token must be supplied together')
    args.results.mkdir(parents=True, exist_ok=True)
    validate_manifest(args.configs)
    def priority(path):
        cfg = json.loads(path.read_text(encoding='utf-8'))
        stage = 0 if cfg.get('group') == 'main_A' and cfg.get('name') == 'sac_w256' else (1 if cfg.get('group') == 'main_A' else 2)
        return stage, path.name
    configs = sorted(args.configs.glob("*.json"), key=priority)
    if not configs:
        raise SystemExit("No configurations found")
    failures, pending = [], []
    for cfg in configs:
        out = args.results / cfg.stem
        if out.exists():
            status = out / "status.json"
            if status.exists() and json.loads(status.read_text())["status"] == "complete":
                runtime = validate_provenance(out)
                if runtime['device'] != args.device or (runtime['execution_workers'] != args.workers
                        and not args.allow_concurrency_change):
                    raise RuntimeError(f"Execution mode mismatch: {out}")
                if json.loads((out / "config.json").read_text()) != json.loads(cfg.read_text()):
                    raise RuntimeError(f"Completed config mismatch: {out}")
                continue
            failures.append(cfg.stem)
            print(f"Preserving incomplete/failed run: {out}; use new results directory for retry", flush=True)
            continue
        if (args.results / f"{cfg.stem}.log").exists():
            failures.append(cfg.stem)
            print(f"Preserving orphan log for {cfg.stem}; retry in a new results directory", flush=True)
            continue
        pending.append(cfg)
    schedule = args.results / f"schedule_{time.time_ns()}.json"
    schedule.write_text(json.dumps(dict(workers=args.workers, device=args.device,
        started_unix=time.time(), allow_concurrency_change=args.allow_concurrency_change, pending=[p.name for p in pending]), indent=2))

    def execute(cfg):
        out = args.results / cfg.stem
        try:
            with (args.results / f"{cfg.stem}.log").open("x", encoding="utf-8") as log:
                result = subprocess.run([sys.executable, str(Path(__file__).with_name("train.py")),
                    "--config", str(cfg), "--out", str(out), "--device", args.device],
                    env={**os.environ, 'IOTA_EXECUTION_WORKERS':str(args.workers)},
                    stdout=log, stderr=subprocess.STDOUT)
            return cfg.stem if result.returncode else None
        except Exception as error:
            print(f"Launch failed for {cfg.stem}: {error!r}", flush=True)
            return cfg.stem

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        if args.ready_file:
            args.ready_file.parent.mkdir(parents=True,exist_ok=True)
            temporary=args.ready_file.with_name(args.ready_file.name+f'.tmp.{os.getpid()}')
            created=False
            try:
                with temporary.open('x',encoding='utf-8') as file:
                    created=True
                    json.dump(dict(pid=os.getpid(),launch_token=args.launch_token,
                        workers=args.workers,pending=len(pending),schedule=str(schedule),
                        ready_unix=time.time()),file)
                os.link(temporary,args.ready_file)  # Atomic publication, refuses existing target.
            finally:
                if created and temporary.exists(): temporary.unlink()
        for failure in pool.map(execute, pending):
            if failure is not None:
                failures.append(failure)
    (args.results / "failures.json").write_text(json.dumps(failures, indent=2))
    raise SystemExit(bool(failures))
