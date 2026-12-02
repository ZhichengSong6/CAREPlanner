"""Round17 diagnostic enrollment and deletion barriers; no motion authorization."""
import hashlib
import json
import os
import subprocess
from pathlib import Path
from run_round8_regression import STUDY, immutable, load, save
from project_storage_budget import record

BASELINE = 'f151f353c2bdb6fecb22775ad8c0f81c827c850f'
W = Path(__file__).resolve().parents[2]
REQUIRED = ('joint_states', 'commands', 'events_and_audits', 'planning_cycles',
            'route_provenance', 'map_checkpoints', 'signed_snapshot_hashes_and_deltas')


def enabled(name):
    if os.environ.get(name) != 'true':
        raise RuntimeError(name + ' defaults off; explicit diagnostic opt-in required')


def stage(root):
    out = Path(root) / STUDY / '612_round17'
    out.mkdir(parents=True, exist_ok=True)
    return out


def enroll(root):
    out = stage(root)
    base = subprocess.check_output(['git', 'rev-parse', BASELINE], cwd=W, text=True).strip()
    immutable(out / 'protocol.json', dict(baseline=base, round=17, no_release=True,
        mainline_acceleration_rad_s2=[.5] * 7, mainline_prior_cells=291,
        diagnostic_prior_cells=1227, hard_floor_m=.005,
        minimal_raw_required=list(REQUIRED), maximum_task_windows=15,
        retention='Keep compressed minimal original inputs until inline report delivered; '
                  'no raw deletion before all required derivations; no cold archive moves.',
        calibration='Fit600+, freeze, then fresh210+; never fit independent validation; one retry at most.',
        fingerprint='Actual loaded native/Python code must match the frozen build, independent of path and configuration.'))
    record(root, reserve=2_000_000_000, label='round17_enrollment')
    return out


def deletion_permitted(manifest, report_delivered=False):
    """A missing or failed derivation blocks deletion, even if disk space is low."""
    if not all(manifest.get('derived', {}).get(k) is True for k in manifest.get('required_derivations', ())):
        return False
    if not manifest.get('required_derivations'):
        return False
    if any(not manifest.get('minimal_raw', {}).get(k) for k in REQUIRED):
        return False
    return bool(report_delivered and manifest.get('minimal_raw_verified'))


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()
