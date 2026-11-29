"""Resolve logical benchmark names without changing NAS files or directories."""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil


@dataclass(frozen=True)
class MappingEntry:
    name: str
    path: Path | None
    error: str | None = None

    def checked_path(self):
        if self.error is not None:
            raise ValueError(self.error)
        return self.path

    def resolve(self, fallback=None):
        path = self.checked_path()
        if path is None:
            path = fallback
        if path is None:
            raise ValueError(f'No path mapping for {self.name}')
        return str(Path(path).resolve(strict=True))


def read_entries(filename=None, *, names=None):
    """Read the manifest once and keep both diagnostics and configured input locations."""
    filename = filename or os.environ.get('DATASET_MAP')
    if not filename:
        return {name: MappingEntry(name, None) for name in names or ()}
    config = Path(filename).resolve(strict=True)
    value = json.loads(config.read_text())
    if not isinstance(value, dict) or type(value.get('version')) is not int or value['version'] != 1:
        raise ValueError('Dataset mapping requires version: 1')
    root = value.get('root', '.')
    if not isinstance(root, str) or '\0' in root:
        raise ValueError('Dataset mapping root must be a path string')
    root = config.parent / root
    datasets = value.get('datasets')
    if not isinstance(datasets, dict):
        raise ValueError('datasets must be an object of logical name -> path')
    errors = value.get('resolution_errors', {})
    if not isinstance(errors, dict) or not all(isinstance(v, str) for v in errors.values()):
        raise ValueError('resolution_errors must map dataset names to diagnostics')

    entries = {}
    selected = dict.fromkeys((*datasets, *errors)) if names is None else names
    for name in selected:
        error = errors.get(name)
        # Older manifests recorded the logical dataset rather than the language-specific key.
        if error is None and name in ('followbench_en', 'followbench_zh'):
            error = errors.get('followbench')
        path = None
        if name in datasets:
            raw = datasets[name]
            if name and isinstance(raw, str) and raw and '\0' not in raw:
                path = root / raw
            elif error is None:
                error = f'Dataset mapping for {name} requires a nonempty path string without NUL'
        entries[name] = MappingEntry(name, path, error)
    return entries


def read_mapping(filename=None, *, names=None):
    """Return configured paths for consumers that need the plain path dictionary."""
    paths = {}
    for name, entry in read_entries(filename, names=names).items():
        path = entry.checked_path()
        if path is not None:
            paths[name] = path
    return paths


def resolve(name, mappings, fallback=None):
    return MappingEntry(name, mappings.get(name)).resolve(fallback)


def working_copy(source, name):
    cache = Path(os.environ.get('DATASET_WORK_CACHE', '/cache/dataset-work'))
    from run_inputs import check_output
    source = Path(source).resolve(strict=True)
    if not name or Path(name).name != name:
        raise ValueError('Dataset work copy requires a single name')
    # Use the eventual child, so siblings under a common cache root are valid.
    from uuid import uuid4
    run = cache/(name+'-'+uuid4().hex)
    check_output(run,[source])
    run.mkdir(parents=True, mode=0o700)
    destination = run / 'data'
    # Dereference links and copy bytes: never use hard links to the immutable NAS source.
    shutil.copytree(source, destination, symlinks=False, copy_function=shutil.copyfile)
    for directory in [destination, *[p for p in destination.rglob('*') if p.is_dir()]]:
        directory.chmod(directory.stat().st_mode | 0o700)
    return str(destination)
