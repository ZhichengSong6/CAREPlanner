"""Freeze the Round32 disposition and measure Round33's starting allocation."""
import os
import subprocess
import time
from collections import defaultdict
from common33 import OUT, R32, ROOT, STUDY, read, save, sha


def disk():
    stop = read(R32 / 'DR/F2_4_disk_stop.json')
    watch = STUDY / 'viscdf_round23/disk_v2/live.json'
    before = read(watch)
    tag = stop['tag']
    groups = {
        'private runtime': ROOT / '.runtime_tmp' / tag,
        'window': R32 / 'windows' / tag,
        'contact stream': R32 / 'contacts' / tag,
        'raw windows': R32 / 'windows',
        'core packets': R32 / 'paper_windows',
        'audit': R32 / 'decision_audit',
        'CUBE receipts': R32 / 'CUBE',
        'paper v5': R32 / 'PKG/v5',
        'all contact streams': R32 / 'contacts',
        'build scratch': ROOT / '.runtime_tmp/viscdf_round32',
    }
    rows = {}
    for name, root in groups.items():
        if root.is_dir():
            result = subprocess.check_output(['du', '-sx', '-B1', '--', str(root)], text=True)
            rows[name] = dict(path=str(root), allocated_bytes=int(result.split()[0]))
    attempt = sorted(
        (dict(path=str(p), logical_bytes=s.st_size, allocated_bytes=s.st_blocks * 512)
         for p in groups['private runtime'].rglob('*')
         if p.is_file() and not p.is_symlink() and (s := p.stat()).st_size >= 10_000_000),
        key=lambda row: -row['allocated_bytes'],
    )
    ledger = R32 / 'DK/files.jsonl.gz'
    value = dict(timestamp_ns=time.time_ns(), monitor_before=before, monitor_after=read(watch),
        prior_inventory_path=str(ledger), round32_reference_growth_bytes=17_150_000_000,
        growth_per_valid_window_bytes=17_150_000_000 / 66,
        observed_current_allocation=rows, large_private_attempt_files=attempt,
        scope='Current allocation is not category growth. The earlier inventory predates deletion and the post-deletion 70.80 GB point. Categories may share inodes.',
        no_file_deleted=True)
    save(OUT / 'DK/initial_inventory.json', value)
    print('DISK_INVENTORY', value['monitor_after']['project_upper_bytes'], flush=True)


def close():
    incremental = R32 / 'PKG/v5/round32_incremental.json'
    data = read(incremental)
    classes = {}
    for cohort, rows in data['groups'].items():
        classes[cohort] = dict(windows=len(rows), reached=sum(row['reached'] for row in rows))
    stop_path = R32 / 'DR/F2_4_disk_stop.json'
    cube_path = R32 / 'CUBE/CUBE2_delta0_libfcl.json'
    save(OUT / 'DR/round32_closeout.json', dict(timestamp_ns=time.time_ns(),
        reason='Round33 user instruction', final_base='F0L', accepted_F2_components=[],
        F2_4=dict(decision='不保留', simple_reached=4, simple_total=6,
                  threshold=5, remaining_10_status='门槛提前判定', prior_stop_sha256=sha(stop_path)),
        F2_5=dict(decision='不做', evidence_sha256=sha(cube_path),
                  reason='现有证据支持体素取整，未建立候选与最终守卫不一致的上线条件'),
        frozen_model='V1', compare_stacks_and_EtP2='未做，最终门槛未过',
        observed_cohorts=classes, incremental_source_sha256=sha(incremental)))


if __name__ == '__main__':
    close()
    disk()
