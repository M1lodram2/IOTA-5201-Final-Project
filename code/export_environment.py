"""Lock this project's installed dependency closure without unrelated packages."""
import argparse
import importlib.metadata as metadata
import json
from pathlib import Path
import platform
from packaging.markers import default_environment
from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOTS = ['torch', 'stable-baselines3', 'sb3-contrib', 'gymnasium[mujoco]',
         'mujoco', 'numpy', 'matplotlib', 'pytest', 'packaging']


def dependency_closure():
    packages, visited = {}, set()
    pending = [Requirement(name) for name in ROOTS]
    environment = default_environment()
    while pending:
        req = pending.pop()
        name = canonicalize_name(req.name)
        key = (name, tuple(sorted(req.extras)))
        dist = metadata.distribution(req.name)
        if req.specifier and not req.specifier.contains(dist.version):
            raise ValueError(f'Unsatisfied dependency: {req}; installed {dist.version}')
        if key in visited:
            continue
        visited.add(key)
        packages[name] = dist.version
        for raw in dist.requires or []:
            dependency = Requirement(raw)
            if dependency.marker is None or any(
                    dependency.marker.evaluate({**environment, 'extra': extra})
                    for extra in {''} | set(req.extras)):
                pending.append(dependency)
    return dict(sorted(packages.items()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    packages = dependency_closure()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/'requirements-server-lock.txt').write_text(
        '# Verified Linux training runtime. Install CUDA PyTorch from the official cu128 index.\n'
        + '\n'.join(f'{name}=={version}' for name,version in packages.items())+'\n', encoding='utf-8')
    (args.output/'runtime.json').write_text(json.dumps(dict(
        python=platform.python_version(),system=platform.system(),machine=platform.machine(),
        roots=ROOTS,packages=packages),indent=2),encoding='utf-8')
    print(f'Validated and recorded {len(packages)} project dependency versions')
