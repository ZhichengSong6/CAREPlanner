#!/usr/bin/env python3
"""Round 40 P0: Verify tag paper1-test-final on e9c8587 and generate SHA-256 archive manifest."""
import hashlib
import json
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path('/home/zhicheng/Project/CAREPlanner')
WT = ROOT / '.worktrees/viscdf-paper-round26'
STUDY = ROOT / 'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
OUT39 = STUDY / 'viscdf_round39'
OUT40 = STUDY / 'viscdf_round40'
BEIJING = timezone(timedelta(hours=8))


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def beijing_now() -> str:
    return datetime.now(BEIJING).strftime('%Y-%m-%d %H:%M:%S UTC+08:00')


def main():
    tag_commit = subprocess.check_output(
        ['git', '-C', str(WT), 'rev-list', '-n', '1', 'paper1-test-final'], text=True
    ).strip()
    assert tag_commit.startswith('e9c8587'), f'Expected paper1-test-final on e9c8587, got {tag_commit}'

    targets = [
        # Frozen P5 outputs & scripts
        ('p5_output', OUT39 / 'P5/test_final_analysis.json'),
        ('p5_output', OUT39 / 'P5/test_final_analysis_original_def.json'),
        ('p5_output', OUT39 / 'P5/test_final_analysis_strict_def.json'),
        ('p5_output', OUT39 / 'P5/amendment_safety_metrics.json'),
        ('p5_script', WT / 'experiments/viscdf_round39/p5_test_analysis39.py'),
        ('p5_script', WT / 'experiments/viscdf_round39/p5_a34_outcome_patch39.py'),
        ('p5_script', WT / 'experiments/viscdf_round39/p5_amendment_safety_metrics39.py'),
        # Preregistration & order & strata locks
        ('prereg', WT / 'experiments/viscdf_round39/TEST_PREREGISTRATION_FINAL.md'),
        ('prereg', OUT39 / 'PREREG/prereg_lock.json'),
        ('prereg', OUT39 / 'PREREG/test_strata_locked.json'),
        ('prereg', OUT39 / 'DR/test_order_registration.json'),
        ('prereg', OUT39 / 'windows/preregistration_TEST_R1.json'),
        ('prereg', OUT39 / 'windows/preregistration_TEST_R2.json'),
        # Amendments A1-A5 & locks
        ('amendment', WT / 'experiments/viscdf_round39/PREREG_AMENDMENT_A1.md'),
        ('amendment', OUT39 / 'PREREG/prereg_amendment_a1_lock.json'),
        ('amendment', WT / 'experiments/viscdf_round39/PREREG_AMENDMENT_A2.md'),
        ('amendment', OUT39 / 'PREREG/prereg_amendment_a2_lock.json'),
        ('amendment', WT / 'experiments/viscdf_round39/PREREG_AMENDMENT_A3.md'),
        ('amendment', OUT39 / 'PREREG/prereg_amendment_a3_lock.json'),
        ('amendment', WT / 'experiments/viscdf_round39/PREREG_AMENDMENT_A4.md'),
        ('amendment', OUT39 / 'PREREG/prereg_amendment_a4_lock.json'),
        ('amendment', WT / 'experiments/viscdf_round39/PREREG_AMENDMENT_A5.md'),
        ('amendment', OUT39 / 'PREREG/prereg_amendment_a5_lock.json'),
        # Safety event logs & testlog
        ('audit', OUT39 / 'SAFETY/q_class_events.jsonl'),
        ('audit', OUT39 / 'SAFETY/contact_events.jsonl'),
        ('audit', OUT39 / 'SAFETY/overshoot_events.jsonl'),
        ('audit', OUT39 / 'TESTLOG/test_file_access.jsonl'),
    ]

    entries = []
    for cat, path in targets:
        assert path.is_file(), f'Missing required archive file: {path}'
        entries.append(dict(
            category=cat,
            path=str(path),
            bytes=path.stat().st_size,
            sha256=sha256_file(path),
        ))

    manifest = dict(
        round=40,
        stage='P0_archive',
        git_tag='paper1-test-final',
        git_tag_commit=tag_commit,
        generated_wall_ns=time.time_ns(),
        generated_beijing=beijing_now(),
        entry_count=len(entries),
        entries=entries,
    )
    out_p = OUT40 / 'P0/paper1_test_final_sha256_manifest.json'
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    # Initialize Round 40 self-release counters
    sr_p = OUT40 / 'DR/self_release_counters.json'
    if not sr_p.is_file():
        sr_p.parent.mkdir(parents=True, exist_ok=True)
        sr_p.write_text(json.dumps(dict(
            round=40, max_per_stage=3,
            counters={f'P{i}': 0 for i in range(7)},
            initialized_beijing=beijing_now(),
            history=[],
        ), indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

    print(f'R40_P0_ARCHIVE_OK tag=paper1-test-final commit={tag_commit} entries={len(entries)} manifest={out_p} sha={sha256_file(out_p)}', flush=True)


if __name__ == '__main__':
    main()
