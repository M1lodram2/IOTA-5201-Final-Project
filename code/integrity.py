"""Reject incomplete manifests and stale training implementations."""
import hashlib
import json
from pathlib import Path

def validate_manifest(configs):
    expected = json.loads((configs.parent / "manifest.json").read_text(encoding="utf-8"))
    actual = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in configs.glob("*.json")}
    if not expected or actual != expected:
        raise ValueError("Configuration manifest mismatch: missing, added, or modified configs")

def validate_provenance(directory):
    provenance = json.loads((directory / "provenance.json").read_text(encoding="utf-8"))
    for name in ["train.py", "variants.py"]:
        current = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
        if provenance["sources"][name] != current:
            raise ValueError(f"Training source changed since run: {directory} / {name}")
    return {**{k:provenance[k] for k in ["packages", "device", "cuda", "gpu"]},
            "execution_workers":provenance.get("execution_workers",1)}
