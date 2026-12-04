"""Create a new full-matrix attempt by copying verified completed runs only."""
import argparse
import json
from pathlib import Path
import shutil
from integrity import validate_manifest, validate_provenance

if __name__ == "__main__":
    p=argparse.ArgumentParser()
    for flag in ["configs","previous","out"]:
        p.add_argument("--"+flag,type=Path,required=True)
    a=p.parse_args()
    validate_manifest(a.configs)
    if a.out.exists():
        raise SystemExit("Retry output must not already exist")
    completed=[]
    for cfg in sorted(a.configs.glob("*.json")):
        source=a.previous/cfg.stem
        status=source/'status.json'
        if status.exists() and json.loads(status.read_text())["status"]=="complete":
            validate_provenance(source)
            if json.loads((source/'config.json').read_text()) != json.loads(cfg.read_text()):
                raise ValueError(f"Config mismatch: {source}")
            completed.append(source)
    a.out.mkdir(parents=True)
    for source in completed:
        shutil.copytree(source,a.out/source.name)
    (a.out/'retry_origin.json').write_text(json.dumps(dict(previous=str(a.previous.resolve()),
        copied=[s.name for s in completed],reason="Preserve completed runs; rerun failures in new attempt"),indent=2))
    print(f"Copied {len(completed)} completed runs; run full manifest against {a.out}")
