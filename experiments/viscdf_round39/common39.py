"""Round 39 paths, constants, frozen manifest helpers, TESTLOG hook, and disk gates (<=92 GB, 98 GB hard stop)."""
import json
import shutil
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

CODE = Path(__file__).resolve().parent
for _p in (
    CODE.parent / 'viscdf_round38',
    CODE.parent / 'viscdf_round37',
    CODE.parent / 'viscdf_round36',
    CODE.parent / 'viscdf_round35',
    CODE.parent / 'viscdf_round34',
):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))
if str(CODE) in sys.path:
    sys.path.remove(str(CODE))
sys.path.insert(0, str(CODE))

from common36 import FAMILIES, MONITOR, OUT as R36, R32, R34, R35, ROOT, STUDY, V8, WORKTREE, read, save, sha

R37 = STUDY / 'viscdf_round37'
R38 = STUDY / 'viscdf_round38'
OUT = STUDY / 'viscdf_round39'
TMP = ROOT / '.runtime_tmp/viscdf_round39'
TESTLOG_PATH = OUT / 'TESTLOG/test_file_access.jsonl'
SEED = 2026112620
BEIJING = timezone(timedelta(hours=8))

# Round 39 launch caps and disk policy (PLAN_r39.md)
FORMAL_LIMIT = 360
NONFORMAL_LIMIT = 15
DISK_LIMIT_BYTES = 100_000_000_000
DISK_RESERVE_BYTES = 8_000_000_000
DISK_MAX_PRELAUNCH_BYTES = DISK_LIMIT_BYTES - DISK_RESERVE_BYTES  # 92.0 GB
DISK_HARD_STOP_BYTES = 98_000_000_000  # 98.0 GB immediate hard stop

VALID_COHORTS = (
    'CAND_AVR_RH',
    'CAND_AVO3S_RH',
    'CAND_AVG_RH',
    'ETP_QUAL',
    'TEST_R1',
    'TEST_R2',
    'SMOKE',
)

HARD_ORIGINAL_DEV = (6, 19, 26, 39)
SIMPLE_DEV = (4, 16, 17, 20, 25, 36)
ALL_ORIGINAL_DEV = (4, 6, 16, 17, 19, 20, 25, 26, 36, 39)
DEVC_VARIANTS = tuple(1000 + f * 10 + b for f in HARD_ORIGINAL_DEV for b in (1, 2, 3, 4))
# GEN v1_native50 accepted set has 39 scenes: 0-indexed 00..39 excluding rejected index 15 (10 dev + 29 test).
SEALED_TEST_SCENES = tuple(i for i in range(0, 40) if i != 15 and i not in ALL_ORIGINAL_DEV)
assert len(SEALED_TEST_SCENES) == 29

JOINT_NAMES = (
    'joint1',
    'joint2',
    'joint3',
    'joint4',
    'wrist_joint1',
    'wrist_joint2',
    'wrist_joint3',
)
URDF_LIMITS = (
    (-3.14, 3.14),
    (-2.30, 2.30),
    (-3.14, 3.14),
    (-2.65, 2.65),
    (-3.14, 3.14),
    (-3.14, 3.14),
    (-1.20, 1.20),
)
NATIVE_MARGIN_RAD = 0.010
NATIVE_LIMITS = (
    (-3.13, 3.13),
    (-2.29, 2.29),
    (-3.13, 3.13),
    (-2.64, 2.64),
    (-3.13, 3.13),
    (-3.13, 3.13),
    (-1.19, 1.19),
)

# Authoritative planner / evaluator goal-arrival tolerances (locked in PROTOCOL_STANDING.md §11)
EE_GOAL_POSITION_TOLERANCE_M = 0.020
EE_GOAL_ORIENTATION_TOLERANCE_RAD = 0.200
GOAL_HOLD_DURATION_S = 0.100
IK_POSITION_TOLERANCE_M = 0.010
SCP_STEP_TOLERANCE_INF_RAD = 0.010
GOAL_JOINT_TOLERANCE_RAD = 0.010
GOAL_FLOAT_TOL_RAD = 1e-6
GOAL_FLOAT_TOL_M = 1e-6


def beijing_now():
    return datetime.now(BEIJING).strftime('%Y-%m-%d %H:%M:%S %Z')


def freeze(path, value):
    path = Path(path)
    if path.is_file():
        if read(path) != value:
            raise RuntimeError(f'Frozen Round 39 record differs: {path}')
    else:
        save(path, value)


def copy_verified(src, dst):
    src, dst = Path(src), Path(dst)
    if not src.is_file():
        raise RuntimeError(f'Missing frozen source file: {src}')
    dst.parent.mkdir(parents=True, exist_ok=True)
    if not dst.exists():
        shutil.copyfile(src, dst)
    if sha(dst) != sha(src):
        raise RuntimeError(f'Frozen reference mismatch: {dst} != {src}')
    return sha(dst)


def init_testlog(path=TESTLOG_PATH):
    """Initialize TESTLOG/test_file_access.jsonl with a metadata header (zero test files touched)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        header = dict(
            kind='header',
            schema=1,
            round=39,
            initialized_wall_ns=time.time_ns(),
            initialized_beijing=beijing_now(),
            sealed_test_scene_count=len(SEALED_TEST_SCENES),
            test_file_access_count_at_init=0,
            note='Every read of any sealed GEN test scene file MUST be logged here via log_test_access().',
        )
        with path.open('a', encoding='utf-8') as fh:
            fh.write(json.dumps(header, ensure_ascii=False) + '\n')
    return path


def log_test_access(actor, path, purpose, *, file_sha256=None, extra=None, log_path=TESTLOG_PATH):
    """Append an auditable Beijing-timestamped + SHA-256 record for every test-file read."""
    log_path = init_testlog(log_path)
    target = Path(path)
    digest = file_sha256
    if digest is None and target.is_file():
        digest = sha(target)
    record = dict(
        kind='test_file_access',
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        actor=str(actor),
        path=str(target),
        purpose=str(purpose),
        sha256=digest,
    )
    if extra:
        record['extra'] = extra
    with log_path.open('a', encoding='utf-8') as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + '\n')
    return record


def check_disk_gate(tag=None, stop_file=None):
    """Enforce Round 39 disk gates: immediate stop >= 98.0 GB, prelaunch <= 92.0 GB."""
    row = read(MONITOR)
    used = row.get('project_upper_bytes')
    if used is None or row.get('scan_error') is not None or row.get('pause_starts'):
        raise RuntimeError(f'Disk monitor unhealthy before {tag}: {row}')
    if used >= DISK_HARD_STOP_BYTES:
        stop_doc = dict(
            wall_ns=time.time_ns(),
            beijing_time=beijing_now(),
            tag=tag,
            project_upper_bytes=used,
            hard_stop_bytes=DISK_HARD_STOP_BYTES,
            reason='Round 39 immediate disk hard stop violated (>= 98.0 GB)',
            monitor=row,
        )
        save(stop_file or (OUT / 'DK/disk_hard_stop.json'), stop_doc)
        raise RuntimeError(f'Round 39 disk HARD STOP before {tag}: {used / 1e9:.3f} GB >= 98.0 GB')
    if used + DISK_RESERVE_BYTES > DISK_LIMIT_BYTES:
        stop_doc = dict(
            wall_ns=time.time_ns(),
            beijing_time=beijing_now(),
            tag=tag,
            project_upper_bytes=used,
            limit_bytes=DISK_MAX_PRELAUNCH_BYTES,
            reason='Round 39 prelaunch disk gate violated (> 92.0 GB)',
            monitor=row,
        )
        save(stop_file or (OUT / 'DK/disk_prelaunch_stop.json'), stop_doc)
        raise RuntimeError(f'Round 39 disk prelaunch gate failed before {tag}: {used / 1e9:.3f} GB > 92.0 GB')
    return row
