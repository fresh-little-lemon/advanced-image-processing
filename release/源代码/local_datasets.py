"""Package-local dataset inventories and generated demonstration input."""
import hashlib
import json
from pathlib import Path

from generate_demo import generate

ROOT = Path(__file__).resolve().parent
MANIFESTS = {
    'dev': 'validation_v1.json',
    'test': 'test_v1.json',
    'external': 'external_test_v1.json',
}
COUNTS = {'dev': 26, 'test': 94, 'external': 13}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_inventory(split):
    manifest = ROOT / 'manifests' / MANIFESTS[split]
    scenes = json.loads(manifest.read_text(encoding='utf-8'))
    if len(scenes) != COUNTS[split] or len({s['scene_id'] for s in scenes}) != len(scenes):
        raise ValueError(f'Invalid bundled inventory: {manifest.name}')
    return manifest, scenes


def validate_inputs(scenes, data):
    """Validate all paths before allocating an experiment output directory."""
    data = Path(data).resolve()
    for scene in scenes:
        for entry in scene['files']:
            file = (data / entry['path']).resolve()
            if not file.is_relative_to(data):
                raise ValueError(f"Input path escapes data directory: {entry['path']}")
            if not file.is_file():
                raise ValueError(f"Missing local data file: {entry['path']}")
            if sha(file) != entry['sha256']:
                raise ValueError(f"Input SHA-256 differs: {entry['path']}")


def setup_run(split, data, output):
    """Return (local manifest, scene rows, data root), or a clear input error."""
    output = Path(output)
    if split != 'demo':
        if data is None:
            raise ValueError('This split requires original images; pass --data with your local data directory.')
        manifest, scenes = read_inventory(split)
        validate_inputs(scenes, data)
        output.mkdir(parents=True, exist_ok=False)
        return manifest, scenes, Path(data).resolve()
    if data is not None:
        raise ValueError('The demo generates its own inputs; do not pass --data.')
    output.mkdir(parents=True, exist_ok=False)
    base = output / 'demo_inputs'
    generate(base)
    files = [{'path': name, 'role': role, 'sha256': sha(base / name)}
             for name, role in [('near-focus.png', 'A'), ('far-focus.png', 'B'),
                                ('all-in-focus-reference.png', 'GT')]]
    scenes = [dict(scene_id='DEMO-001', dataset='generated_demo', split='demo', files=files)]
    manifest = base / 'manifest.json'
    manifest.write_text(json.dumps(scenes, indent=2) + '\n', encoding='utf-8')
    return manifest, scenes, base.resolve()
