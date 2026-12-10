"""Round32 paths and atomic records; no launch or retirement on import."""
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
PARENT_CODE = HERE.parent / 'viscdf_round31'
# Read the parent path authority in its own module name. Importing a Round32
# offline helper must never poison the runtime's paths_config31 module cache.
_spec = importlib.util.spec_from_file_location('_round32_parent_paths', PARENT_CODE/'paths_config31.py')
_paths = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_paths)
ROOT, WORKTREE, STUDY, CONDA_PYTHON, SYSTEM_PYTHON = (
    getattr(_paths, k) for k in ('ROOT','WORKTREE','STUDY','CONDA_PYTHON','SYSTEM_PYTHON'))

CONFIG_PATH = HERE / 'paths32.json'
CONFIG = json.loads(CONFIG_PATH.read_text())
OUT = STUDY / CONFIG['round']
TMP = (ROOT / CONFIG['scratch']).resolve()
IMAGES = (ROOT / CONFIG['shared_images']).resolve()
R31 = STUDY / 'viscdf_round31'


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_name(p.name + '.new.' + str(os.getpid()))
    with q.open('w') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(q, p)


def append(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open('a') as stream:
        stream.write(json.dumps(value, separators=(',', ':')) + '\n')
        stream.flush()
        os.fsync(stream.fileno())


def under(path, base):
    path, base = Path(path), Path(base)
    a, b = path.parts, base.parts
    if not b:
        return not path.is_absolute()
    return len(a) >= len(b) and a[:len(b)] == b
