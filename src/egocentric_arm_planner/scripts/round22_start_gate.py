"""Persistent experiment start refusal. No operation clears a stop marker."""
from pathlib import Path


def assert_no_global_stop(marker):
    path=Path(marker)
    if path.exists():
        raise RuntimeError('Round22 global stop refuses further windows: '+str(path)+' '+path.read_text())
