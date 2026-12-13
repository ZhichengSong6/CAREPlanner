#!/usr/bin/env python3
"""Dual-directory fail-closed regression for Round 38 prearm disk gate hook & retry tag resolution."""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

CODE = Path(__file__).resolve().parent
WORKTREE = CODE.parents[1]
if str(CODE) not in sys.path:
    sys.path.insert(0, str(CODE))

from common38 import OUT, TMP, beijing_now, save, sha

EXPECTED_R32_PREARM_SHA = 'c8f19fa7b413b3add3fa97d176f7b24d69f3429b573e38db2c0e697c97ee5e32'


def _budget_eval(prearm_mod, upper_bytes):
    """Execute exact disk budget check inside hooked round22_prearm.prearm()."""
    consts = prearm_mod.prearm.__code__.co_consts
    assert 14e9 not in consts, 'Stale 14 GB reserve still present in compiled round22_prearm.prearm'
    assert 8e9 in consts and 98e9 in consts, f'Round 38 8e9/98e9 constants missing from {consts}'
    # Execute the exact budget check via prearm() with mocked DISK/live.json and short deadline
    with tempfile.TemporaryDirectory(prefix='r38_prearm_disk_test_') as td:
        td_path = Path(td)
        fake_disk = td_path / 'disk'
        fake_disk.mkdir()
        fake_win = td_path / 'win' / 'test_tag_1'
        fake_win.mkdir(parents=True)
        fake_out = td_path / 'out'
        fake_out.mkdir()
        now_ns = time.time_ns()
        live = dict(
            schema=2,
            wall_ns=now_ns,
            whole_scan_age_s=0.5,
            quick_age_s=0.5,
            pause_starts=False,
            watch_tag='test_tag_1',
            project_upper_bytes=upper_bytes,
        )
        (fake_disk / 'live.json').write_text(json.dumps(live), encoding='utf-8')

        old_disk = prearm_mod.DISK
        old_out = prearm_mod.OUT
        old_env = os.environ.get('CARE_ROUND25_WINDOW_DIR')
        old_rospy = prearm_mod.rospy
        old_mono = prearm_mod.time.monotonic
        ticks = iter([0.0, 0.0, 200.0, 200.0])

        class _StopAfterDisk(RuntimeError):
            pass

        def _fake_pub(*args, **kwargs):
            raise _StopAfterDisk('passed_disk_gate')

        try:
            prearm_mod.DISK = fake_disk
            prearm_mod.OUT = fake_out
            os.environ['CARE_ROUND25_WINDOW_DIR'] = str(fake_win)
            prearm_mod.rospy = SimpleNamespace(Publisher=_fake_pub)
            prearm_mod.time.monotonic = lambda: next(ticks, 200.0)
            prearm_mod.prearm()
        except _StopAfterDisk:
            return True
        except RuntimeError as exc:
            if 'Disk monitoring/start gate did not recover before deadline' in str(exc):
                return False
            raise
        finally:
            prearm_mod.DISK = old_disk
            prearm_mod.OUT = old_out
            prearm_mod.rospy = old_rospy
            prearm_mod.time.monotonic = old_mono
            if old_env is None:
                os.environ.pop('CARE_ROUND25_WINDOW_DIR', None)
            else:
                os.environ['CARE_ROUND25_WINDOW_DIR'] = old_env
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--receipt', type=str, default=None)
    args = ap.parse_args()

    # 1. Verify frozen R32 round22_prearm.py is byte-for-byte untouched
    r32_prearm = WORKTREE / 'experiments/viscdf_round32/harness/round22_prearm.py'
    r32_sha = sha(r32_prearm)
    assert r32_sha == EXPECTED_R32_PREARM_SHA, f'R32 round22_prearm.py SHA drifted: {r32_sha}'

    # 2. Activate Round 38 namespace and import round22_prearm through hook
    os.environ['CARE_ROUND38_LAUNCH_CONFIG'] = str(TMP / 'bootstrap/config.json')
    sys.modules.pop('round22_prearm', None)
    import namespace38

    namespace38.activate()
    import round22_prearm

    assert getattr(round22_prearm, '_round38_disk_gate_active', False) is True
    assert getattr(round22_prearm, '_round38_disk_reserve_bytes', None) == 8_000_000_000
    assert getattr(round22_prearm, '_round38_disk_hard_stop_bytes', None) == 98_000_000_000

    # 3. Verify exact pass/fail thresholds (<= 92.0 GB pass; > 92.0 GB & >= 98.0 GB fail-closed)
    cases = [
        (85_912_461_312, True, 'pre_slot57_85.91GB'),
        (87_676_260_352, True, 'slot57_staged_87.68GB'),
        (92_000_000_000, True, 'exact_92.0GB_boundary'),
        (92_000_000_001, False, 'over_92.0GB_by_1B'),
        (98_000_000_000, False, 'exact_98.0GB_hard_stop'),
        (None, False, 'missing_upper_bytes'),
    ]
    results = []
    for upper, expected, label in cases:
        got = _budget_eval(round22_prearm, upper)
        assert got is expected, f'{label}: got {got}, expected {expected}'
        results.append(dict(label=label, upper_bytes=upper, expected=expected, got=got, passed=True))

    # 4. Verify retry tag formatting in p3_conf_run38.py against real preregistration row 56 (slot 57)
    import p3_conf_run38
    from common38 import read

    row56 = read(OUT / 'windows/preregistration_P3_CONF.json')['rows'][56]
    assert p3_conf_run38.tag_for_p3_row(row56, 1) == 'c642r38p3f3abp1263028e1'
    assert p3_conf_run38.tag_for_p3_row(row56, 2) == 'c642r38p3f3abp1263028e1retry1'

    payload = dict(
        round=38,
        test='r38_prearm_disk_gate_regression',
        cwd=str(Path.cwd()),
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        passed=True,
        r32_prearm_sha256=r32_sha,
        namespace38_sha256=sha(CODE / 'namespace38.py'),
        p3_conf_run38_sha256=sha(CODE / 'p3_conf_run38.py'),
        cases=results,
    )
    if args.receipt:
        save(Path(args.receipt), payload)
    print(f'R38_PREARM_DISK_GATE_PASS cwd={Path.cwd()} cases={len(results)}', flush=True)


if __name__ == '__main__':
    main()
