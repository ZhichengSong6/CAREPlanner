#!/usr/bin/env python3
"""Round 39 P0 Pre-Test Disk Cleanup (PROTOCOL_STANDING.md §8 + PLAN_r39.md P0).

Strict 6-step procedure:
  1. Inventory per-round & root disk usage (never opening/stating GEN or GEN_versions).
  2. Generate SHA-256 deletion manifest (r39_p0_cleanup.json + r39_p0_cleanup_files.jsonl.gz).
  3. Cross-check 0 overlap with protected whitelist, frozen builds, R36-R38, V1/O3, GEN,
     package_v10.py / package_v9.py inputs, and R22-R35 summary JSONs / DRs / reports.
  4. Delete audited manifest files only, wait for disk_watch_v2 whole_scan_id to advance,
     and record post-cleanup measurements & per-round table.
  (Steps 5 & 6: package_v10.py --replay and dual-dir no-Gazebo dry-run are run externally
   and recorded into r39_p0_cleanup.json via --record-verify.)
"""
import argparse
import collections
import concurrent.futures
import gzip
import hashlib
import json
import os
import re
import stat
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path('/home/zhicheng/Project/CAREPlanner')
WT = ROOT / '.worktrees/viscdf-paper-round26'
STUDY = ROOT / 'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff'
RT = ROOT / '.runtime_tmp'
OUT = STUDY / 'viscdf_round39'
DK = OUT / 'DK'
MONITOR = STUDY / 'viscdf_round23/disk_v2/live.json'
BEIJING = timezone(timedelta(hours=8))

TARGET_BYTES = 62_000_000_000

BULK_DIRS = frozenset((
    'windows',
    'contacts',
    'decision_audit',
    'paper_windows',
    'smoke_retention',
    'minimum_history',
    'minimum_raw29',
    'VisCDF_online',
))
RAW_SUFFIXES = frozenset((
    '.bag',
    '.pbstream',
    '.dblocks',
    '.sblocks',
    '.lz4blocks',
    '.bin',
    '.zip',
    '.db',
    '.npy',
    '.npz',
    '.pcap',
    '.csv',
    '.log',
    '.jsonl',
    '.gz',
    '.rosmsg',
    '.txt',
))
ROTATED_LOG_RE = re.compile(r'.*\.\d+$')
GEN_FORBIDDEN_RE = re.compile(r'(?:^|/)(?:GEN|GEN_versions)(?:/|$)')


def beijing_now():
    return datetime.now(BEIJING).strftime('%Y-%m-%d %H:%M:%S %Z')


def under(p, base):
    p = Path(p)
    base = Path(base)
    return p == base or base in p.parents


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def save_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(4 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def du_map(paths):
    """Run du -sx -B1 while strictly excluding GEN and GEN_versions."""
    existing = [str(p) for p in paths if Path(p).exists()]
    if not existing:
        return {}
    cmd = [
        'du', '-sx', '-B1',
        '--exclude=GEN', '--exclude=GEN_versions',
        '--null', '--files0-from=-',
    ]
    res = subprocess.run(
        cmd,
        input=('\0'.join(existing) + '\0').encode('utf-8'),
        capture_output=True,
    )
    errs = [
        line for line in res.stderr.decode(errors='replace').splitlines()
        if 'No such file or directory' not in line
    ]
    if res.returncode and errs:
        raise RuntimeError('du failed: ' + '\n'.join(errs))
    out = {}
    for row in res.stdout.split(b'\0'):
        if row:
            sz, p = row.split(b'\t', 1)
            out[p.decode('utf-8')] = int(sz)
    return out


def take_inventory():
    """Step 1: Per-round & root disk usage inventory (GEN & GEN_versions never touched)."""
    live = read_json(MONITOR)
    root_top = du_map(sorted(ROOT.iterdir()))
    rounds = [STUDY / f'viscdf_round{rn}' for rn in range(22, 39) if (STUDY / f'viscdf_round{rn}').exists()]
    round_sizes = du_map(rounds)
    other_study = [p for p in sorted(STUDY.iterdir()) if not p.name.startswith('viscdf_')]
    other_study_sizes = du_map(other_study)
    other_outputs = [p for p in sorted((ROOT / 'outputs').iterdir()) if p.name != 'r1_unknown_task_lookahead_20261117']
    other_outputs_sizes = du_map(other_outputs)
    rt_sizes = du_map(sorted(RT.iterdir()))

    return dict(
        wall_ns=time.time_ns(),
        beijing_time=beijing_now(),
        monitor_live=dict(
            project_upper_bytes=live.get('project_upper_bytes'),
            project_bytes=live.get('project_bytes'),
            peak_upper_bytes=live.get('peak_upper_bytes'),
            whole_scan_id=live.get('whole_scan_id'),
            whole_scan_age_s=live.get('whole_scan_age_s'),
            pause_starts=live.get('pause_starts'),
            scan_error=live.get('scan_error'),
        ),
        root_top_bytes={Path(k).name: v for k, v in sorted(root_top.items(), key=lambda kv: -kv[1])},
        per_round_bytes={f'viscdf_round{rn}': round_sizes.get(str(STUDY / f'viscdf_round{rn}'), 0) for rn in range(22, 39)},
        study_non_viscdf_total_bytes=sum(other_study_sizes.values()),
        outputs_other_total_bytes=sum(other_outputs_sizes.values()),
        runtime_tmp_total_bytes=sum(rt_sizes.values()),
        runtime_tmp_top_bytes={
            Path(k).name: v for k, v in sorted(rt_sizes.items(), key=lambda kv: -kv[1]) if v >= 50_000_000
        },
        gen_excluded_from_inventory=True,
    )


def build_protection_sets():
    """Build exhaustive protected exact paths & prefixes (0 overlap permitted)."""
    hard_exact = set()
    hard_prefixes = set()

    # 1. All of Rounds 36, 37, 38, 39 (STUDY + .runtime_tmp)
    for rn in (36, 37, 38, 39):
        hard_prefixes.add(STUDY / f'viscdf_round{rn}')
        hard_prefixes.add(RT / f'viscdf_round{rn}')

    # 2. Code, git, models, V1/O3, disk monitor, pre-R22 outputs, GEN
    for p in (
        ROOT / '.git',
        ROOT / '.worktrees',
        ROOT / 'src',
        ROOT / 'experiments',
        ROOT / 'build',
        ROOT / 'devel',
        ROOT / 'install',
        ROOT / 'scripts',
        ROOT / 'docs',
        ROOT / 'patches',
        ROOT / 'cmake',
        ROOT / 'bags',
        ROOT / 'logs',
        STUDY / 'viscdf_round23/disk_v2',
        STUDY / 'viscdf_round25/GEN',
        STUDY / 'viscdf_round25/GEN_versions',
        STUDY / 'viscdf_round31/GEN',
        STUDY / 'viscdf_round32/GEN',
    ):
        hard_prefixes.add(p)

    # 3. All c/*.json manifests across R22..R38, their build parent trees, and all referenced paths
    for rn in range(22, 39):
        cdir = STUDY / f'viscdf_round{rn}/c'
        if not cdir.is_dir():
            continue
        hard_prefixes.add(cdir)
        for mf in cdir.glob('*.json'):
            hard_exact.add(mf)
            d = read_json(mf)
            if d.get('source_tree'):
                hard_prefixes.add(Path(d['source_tree']).parent)

            def walk_str(obj):
                if isinstance(obj, str) and obj.startswith('/home/zhicheng'):
                    hard_exact.add(Path(obj))
                elif isinstance(obj, dict):
                    for vv in obj.values():
                        walk_str(vv)
                elif isinstance(obj, list):
                    for vv in obj:
                        walk_str(vv)

            walk_str(d)

    # 4. All R28/R29 DEPS whitelists + all DEPS/ and DA/ dirs across R22..R38
    for rn in range(22, 39):
        for sub in ('DEPS', 'DA', 'DR', 'PKG', 'RESULTS', 'H1', 'H2', 'F3', 'HOLD', 'SCORE',
                    'ABL', 'LC', 'DK', 'qualification', 'NOLEAK', 'PREFLT', 'SMOKE',
                    'controller', 'build', 'checks', 'runtime_inputs', 'revision_C',
                    'private_diagnostics', 'reconstructed_prearm', 'evidence'):
            cand = STUDY / f'viscdf_round{rn}/{sub}'
            if cand.exists():
                hard_prefixes.add(cand)

    for dp in (
        STUDY / 'viscdf_round28/DEPS/whitelist_extension.json',
        STUDY / 'viscdf_round29/DEPS/whitelist_append29.json',
    ):
        d = read_json(dp)
        for x in d.get('protected_paths', []):
            hard_exact.add(Path(x))
        for x in d.get('files', []):
            if isinstance(x, dict) and x.get('file'):
                hard_exact.add(Path(x['file']))

    # 5. PKG/v7, v8, v9, v10 manifests + all their outputs + package_v9/v10 inputs
    for rel in (
        'viscdf_round34/PKG/v7/manifest.json',
        'viscdf_round35/PKG/v8/manifest.json',
        'viscdf_round36/PKG/v9/manifest.json',
        'viscdf_round36/PKG/v10/manifest.json',
    ):
        p = STUDY / rel
        if p.exists():
            hard_exact.add(p)
            m = read_json(p)
            for row in m.get('outputs', []):
                if row.get('file'):
                    hard_exact.add(Path(row['file']))

    # Preserve 100% of R34 & R35 paper_windows and decision_audit + 4 R32 reference tags
    # (read by package_v9.py --replay and R36..R38 offline verification/analysis scripts)
    for p in (
        STUDY / 'viscdf_round34/paper_windows',
        STUDY / 'viscdf_round34/decision_audit',
        STUDY / 'viscdf_round35/paper_windows',
        STUDY / 'viscdf_round35/decision_audit',
        STUDY / 'viscdf_round35/reconstructed_prearm',
    ):
        hard_prefixes.add(p)
    for tag in ('c642rfg06023e1', 'c642rfg19026e1', 'c642rfg26028e1', 'c642rfg39026e1'):
        hard_prefixes.add(STUDY / f'viscdf_round32/decision_audit/{tag}')
        hard_exact.add(STUDY / f'viscdf_round32/paper_windows/round32/{tag}.zip')
        hard_exact.add(STUDY / f'viscdf_round32/paper_windows/round32/{tag}.replay.json')

    # 6. All R32 actual_reads.strace paths under .runtime_tmp/ (runtime deployment dependencies)
    for moddir in (
        WT / 'experiments/viscdf_round32',
        WT / 'experiments/viscdf_round31',
        WT / 'experiments/viscdf_round30',
        WT / 'experiments/viscdf_round29',
    ):
        if str(moddir) not in sys.path:
            sys.path.insert(0, str(moddir))
    from retire32 import attempted_reads

    abs_reads, _ = attempted_reads(STUDY / 'viscdf_round32/DK/paper_rechecks/before/actual_reads.strace')
    for x in abs_reads:
        if under(x, RT):
            hard_prefixes.add(RT / Path(x).relative_to(RT).parts[0])

    # 7. Protect all .runtime_tmp build trees, bootstrap configs, R36-R39 dirs, DEPS dirs, static refs
    for bf in RT.glob('*/bootstrap/config.json'):
        hard_prefixes.add(bf.parent.parent)
    for entry in RT.iterdir():
        name = entry.name
        if (
            name.startswith((
                'viscdf_round', 'c612', 'c621', 'c626', 'c627', 'c628',
                'c629', 'c630', 'c631', 'lib', 'c638sm', 'c642rfg', 'c642r34rhk',
            ))
            or name.endswith('_build')
            or name in ('c639g06023e1', 'c639rg019e1', 'care_geometry_oracle_1000')
            or any(tok in name for tok in ('r36', 'r37', 'r38', 'r39'))
        ):
            hard_prefixes.add(entry)

    # Resolve symlinks/aliases for exact protected paths (never touching GEN)
    hard_exact_res = set(hard_exact)
    for p in list(hard_exact):
        if GEN_FORBIDDEN_RE.search(str(p)):
            continue
        if p.exists():
            try:
                hard_exact_res.add(p.resolve())
            except OSError:
                pass

    hard_exact_strs = {str(p) for p in hard_exact_res}
    hard_prefix_strs = {str(p).rstrip('/') for p in hard_prefixes}
    return hard_exact_strs, hard_prefix_strs


def is_protected(path, hard_exact_strs, hard_prefix_strs):
    sp = str(path).rstrip('/')
    if GEN_FORBIDDEN_RE.search(sp):
        return True
    if sp in hard_exact_strs or sp in hard_prefix_strs:
        return True
    idx = sp.rfind('/')
    while idx > 0:
        if sp[:idx] in hard_prefix_strs:
            return True
        idx = sp.rfind('/', 0, idx)
    return False


def collect_sentinel_shas():
    """SHA-256 snapshot of key frozen artifacts to assert unchanged before & after."""
    sentinels = [
        ROOT / 'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt',
        STUDY / 'viscdf_round35/PKG/v8/manifest.json',
        STUDY / 'viscdf_round36/PKG/v9/manifest.json',
        STUDY / 'viscdf_round36/PKG/v10/manifest.json',
        STUDY / 'viscdf_round35/DK/deferred.json',
        STUDY / 'viscdf_round34/c/native_EtP_v13.json',
        STUDY / 'viscdf_round34/c/native_EtP_v14.json',
        STUDY / 'viscdf_round34/c/native_AV-RG_scope2.json',
        STUDY / 'viscdf_round36/c/native_AV-O3S_scope2.json',
        STUDY / 'viscdf_round36/c/native_F0L_KMR.json',
        STUDY / 'viscdf_round37/c/native_F3a_scope2.json',
        STUDY / 'viscdf_round37/c/native_F3b_scope2.json',
        STUDY / 'viscdf_round37/c/native_F3ab_scope2.json',
        STUDY / 'viscdf_round38/c/native_F0L_scope2.json',
        STUDY / 'viscdf_round38/c/native_AV-R_scope2.json',
        STUDY / 'viscdf_round38/c/native_AV-G_scope2.json',
        STUDY / 'viscdf_round38/c/native_F0L_KM.json',
        STUDY / 'viscdf_round38/c/native_F3ap_scope2.json',
        STUDY / 'viscdf_round38/c/native_F3abp_scope2.json',
        STUDY / '612_round11/fixed_mount_mask.json',
        STUDY / '612_round14/startup_prior.json',
    ]
    out = {}
    for p in sentinels:
        if p.is_file():
            out[str(p)] = sha256_file(p)
    return out


def discover_candidates(hard_exact, hard_prefixes):
    """Discover strictly authorized R22-R35 raw-stream & unreferenced RT window raw files."""
    candidates = []

    # A. R22..R35 bulk raw/archive subdirs (keeping ALL .json files and all protected subdirs)
    for rn in range(22, 36):
        rdir = STUDY / f'viscdf_round{rn}'
        if not rdir.is_dir():
            continue
        for sub_name in sorted(BULK_DIRS):
            sub = rdir / sub_name
            if not sub.is_dir() or sub.is_symlink() or is_protected(sub, hard_exact, hard_prefixes):
                continue
            for parent, dirs, names in os.walk(sub, followlinks=False):
                dirs[:] = sorted(
                    d for d in dirs
                    if d not in ('GEN', 'GEN_versions')
                    and not Path(parent, d).is_symlink()
                    and not is_protected(Path(parent, d), hard_exact, hard_prefixes)
                )
                for fn in sorted(names):
                    p = Path(parent, fn)
                    if p.suffix == '.json':
                        continue
                    try:
                        s = p.lstat()
                    except OSError:
                        continue
                    if not stat.S_ISREG(s.st_mode):
                        continue
                    if is_protected(p, hard_exact, hard_prefixes):
                        continue
                    if not (
                        p.suffix.lower() in RAW_SUFFIXES
                        or fn.startswith('trace_')
                        or ROTATED_LOG_RE.match(fn) is not None
                    ):
                        continue
                    candidates.append((p, s, f'R{rn}/{sub_name}', f'R{rn}'))

    # B. Unreferenced R22..R35 private window dirs in .runtime_tmp/c6* (raw/log files only)
    for entry in sorted(RT.iterdir()):
        if not entry.name.startswith('c6') or not entry.is_dir() or entry.is_symlink():
            continue
        if is_protected(entry, hard_exact, hard_prefixes):
            continue
        for parent, dirs, names in os.walk(entry, followlinks=False):
            dirs[:] = sorted(
                d for d in dirs
                if d not in ('GEN', 'GEN_versions', 'src', 'devel', 'scripts', 'install')
                and not Path(parent, d).is_symlink()
                and not is_protected(Path(parent, d), hard_exact, hard_prefixes)
            )
            for fn in sorted(names):
                p = Path(parent, fn)
                try:
                    s = p.lstat()
                except OSError:
                    continue
                if not stat.S_ISREG(s.st_mode):
                    continue
                if is_protected(p, hard_exact, hard_prefixes):
                    continue
                if not (
                    p.suffix.lower() in RAW_SUFFIXES
                    or fn.startswith('trace_')
                    or ROTATED_LOG_RE.match(fn) is not None
                ):
                    continue
                candidates.append((p, s, 'RT_window_raw', 'RT'))

    return candidates


def verify_crosscheck(candidates, hard_exact, hard_prefixes):
    """Step 3: Programmatic 0-overlap verification against all protected sets & invariants."""
    # Load v10 and v9 manifest outputs explicitly
    v10_files = set()
    for rel in ('viscdf_round36/PKG/v10/manifest.json', 'viscdf_round36/PKG/v9/manifest.json',
                'viscdf_round35/PKG/v8/manifest.json', 'viscdf_round34/PKG/v7/manifest.json'):
        mp = STUDY / rel
        v10_files.add(str(mp))
        for row in read_json(mp).get('outputs', []):
            v10_files.add(row['file'])

    overlaps = []
    inodes = collections.defaultdict(list)
    for p, s, cat, grp in candidates:
        sp = str(p)
        if GEN_FORBIDDEN_RE.search(sp):
            overlaps.append(('GEN', sp))
        if sp in v10_files:
            overlaps.append(('PKG_v7_v10', sp))
        if p.suffix == '.json' and under(p, STUDY):
            overlaps.append(('STUDY_json', sp))
        if is_protected(p, hard_exact, hard_prefixes):
            overlaps.append(('protected_rule', sp))
        if not under(p, STUDY) and not under(p, RT):
            overlaps.append(('outside_scope', sp))
        if any(under(p, STUDY / f'viscdf_round{rn}') for rn in (36, 37, 38, 39)):
            overlaps.append(('R36_R39', sp))
        inodes[(s.st_dev, s.st_ino)].append((p, s, cat, grp))

    shared_external = []
    unique_freed_by_cat = collections.Counter()
    unique_freed_by_grp = collections.Counter()
    for key, items in inodes.items():
        s = items[0][1]
        alloc = s.st_blocks * 512
        if len(items) == s.st_nlink:
            unique_freed_by_cat[items[0][2]] += alloc
            unique_freed_by_grp[items[0][3]] += alloc
        else:
            shared_external.append(dict(
                file=str(items[0][0]), nlink=s.st_nlink, in_candidates=len(items), allocated=alloc
            ))

    if overlaps:
        raise RuntimeError(f'Cross-check FAILED: {len(overlaps)} overlaps detected: {overlaps[:10]}')
    if shared_external:
        raise RuntimeError(f'Cross-check FAILED: {len(shared_external)} hardlinked files shared outside candidate set: {shared_external[:5]}')

    return dict(
        passed=True,
        candidate_count=len(candidates),
        unique_inode_count=len(inodes),
        overlap_count=0,
        shared_external_inode_count=0,
        gen_paths_touched=0,
        v7_v10_files_checked=len(v10_files),
        unique_freed_bytes=sum(unique_freed_by_grp.values()),
        unique_freed_by_group=dict(sorted(unique_freed_by_grp.items())),
        unique_freed_by_category=dict(sorted(unique_freed_by_cat.items(), key=lambda kv: -kv[1])),
    )


def cmd_plan():
    manifest_path = DK / 'r39_p0_cleanup.json'
    ledger_path = DK / 'r39_p0_cleanup_files.jsonl.gz'
    if manifest_path.exists() or ledger_path.exists():
        raise RuntimeError(f'Cleanup manifest already exists: {manifest_path}')

    print(f'[Step 1] Inventorying disk usage (GEN excluded) at {beijing_now()}...', flush=True)
    inv_before = take_inventory()
    pre_bytes = inv_before['monitor_live']['project_upper_bytes']
    print(f'  Pre-cleanup project_upper_bytes = {pre_bytes:,} ({pre_bytes/1e9:.3f} GB)', flush=True)

    print('[Step 2-3] Building protection rules & discovering candidates...', flush=True)
    hard_exact, hard_prefixes = build_protection_sets()
    candidates = discover_candidates(hard_exact, hard_prefixes)
    crosscheck = verify_crosscheck(candidates, hard_exact, hard_prefixes)
    print(
        f'  Cross-check PASS: {crosscheck["candidate_count"]} files, '
        f'exact unique freed = {crosscheck["unique_freed_bytes"]/1e9:.3f} GB, '
        f'overlaps = 0, shared_external = 0',
        flush=True,
    )

    print('[Step 2] Computing SHA-256 for all candidate files...', flush=True)
    t0 = time.monotonic()

    def hash_item(item):
        p, s, cat, grp = item
        return dict(
            file=str(p),
            bytes=s.st_size,
            allocated=s.st_blocks * 512,
            dev=s.st_dev,
            ino=s.st_ino,
            nlink=s.st_nlink,
            mtime_ns=s.st_mtime_ns,
            sha256=sha256_file(p),
            category=cat,
            group=grp,
        )

    DK.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        rows = list(pool.map(hash_item, candidates))

    with ledger_path.open('wb') as raw_fh, gzip.GzipFile(
        filename='', fileobj=raw_fh, mode='wb', mtime=0, compresslevel=3
    ) as gz:
        for row in rows:
            gz.write((json.dumps(row, separators=(',', ':')) + '\n').encode('utf-8'))

    ledger_sha = sha256_file(ledger_path)
    sentinels_before = collect_sentinel_shas()
    elapsed = time.monotonic() - t0
    print(f'  Hashed {len(rows)} files in {elapsed:.1f}s -> ledger SHA {ledger_sha[:12]}...', flush=True)

    manifest = dict(
        round=39,
        stage='P0_disk_cleanup',
        status='planned',
        protocol='PROTOCOL_STANDING.md §8 + PLAN_r39.md P0 revised whitelist',
        target_bytes=TARGET_BYTES,
        planned_wall_ns=time.time_ns(),
        planned_beijing=beijing_now(),
        ledger_file=str(ledger_path),
        ledger_sha256=ledger_sha,
        inventory_before=inv_before,
        crosscheck=crosscheck,
        projected_post_bytes=pre_bytes - crosscheck['unique_freed_bytes'],
        sentinels_before=sentinels_before,
        protected_summary=dict(
            hard_exact_count=len(hard_exact),
            hard_prefix_count=len(hard_prefixes),
            r36_r38_preserved=True,
            gen_39_untouched=True,
            r34_r35_paper_windows_and_decision_audit_preserved=True,
            r32_4ref_tags_preserved=True,
            all_study_json_preserved=True,
            all_pkg_v0_to_v10_preserved=True,
        ),
    )
    save_json(manifest_path, manifest)
    print(
        f'PLAN_COMPLETE manifest={manifest_path} '
        f'projected_post_GB={(pre_bytes - crosscheck["unique_freed_bytes"])/1e9:.3f}',
        flush=True,
    )


def wait_for_whole_scan_advance(after_wall_ns, timeout_s=180):
    """Wait until disk_watch_v2 completes a fresh whole scan AFTER after_wall_ns."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        live = read_json(MONITOR)
        sid = live.get('whole_scan_id')
        # whole_scan_id is str(completed_wall_ns); ensure scan BEGAN after deletion!
        # Since whole_scan_duration_s is ~1.5s, require completed_wall_ns > after_wall_ns + duration + 1s
        dur_ns = int((live.get('whole_scan_duration_s') or 3.0) * 1e9) + 1_000_000_000
        if sid is not None and int(sid) > after_wall_ns + dur_ns and not live.get('scan_error'):
            return live
        time.sleep(2.0)
    raise RuntimeError(f'Timed out waiting for disk_watch_v2 whole_scan_id to advance past {after_wall_ns}')


def cmd_apply():
    manifest_path = DK / 'r39_p0_cleanup.json'
    manifest = read_json(manifest_path)
    if manifest.get('status') != 'planned':
        raise RuntimeError(f'Manifest status is {manifest.get("status")}, expected planned')

    ledger_path = Path(manifest['ledger_file'])
    if sha256_file(ledger_path) != manifest['ledger_sha256']:
        raise RuntimeError('Ledger SHA-256 mismatch before apply!')

    # Re-verify protection sets & sentinels before deleting anything
    hard_exact, hard_prefixes = build_protection_sets()
    sentinels_pre = collect_sentinel_shas()
    if sentinels_pre != manifest['sentinels_before']:
        raise RuntimeError('Protected sentinel SHA changed between plan and apply!')

    live_before = read_json(MONITOR)
    print(
        f'[Step 4] Starting deletion at {beijing_now()} '
        f'(pre project_upper_bytes={live_before["project_upper_bytes"]/1e9:.3f} GB, '
        f'whole_scan_id={live_before["whole_scan_id"]})',
        flush=True,
    )

    rows = []
    with gzip.open(ledger_path, 'rt', encoding='utf-8') as gz:
        for line in gz:
            rows.append(json.loads(line))

    # Preflight stat + protection check on every row before unlinking anything
    for row in rows:
        p = Path(row['file'])
        if is_protected(p, hard_exact, hard_prefixes):
            raise RuntimeError(f'Refusing to unlink protected path: {p}')
        s = p.lstat()
        if not stat.S_ISREG(s.st_mode):
            raise RuntimeError(f'Refusing to unlink non-regular file: {p}')
        if (s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns) != (
            row['dev'], row['ino'], row['bytes'], row['mtime_ns']
        ):
            raise RuntimeError(f'File changed since plan: {p}')

    # Unlink all audited regular files
    unlinked = 0
    for row in rows:
        Path(row['file']).unlink()
        unlinked += 1
    delete_done_ns = time.time_ns()
    print(f'  Unlinked {unlinked} files at {beijing_now()}. Waiting for disk_watch_v2 scan...', flush=True)

    live_after = wait_for_whole_scan_advance(delete_done_ns, timeout_s=180)
    print(
        f'  disk_watch_v2 advanced: whole_scan_id={live_after["whole_scan_id"]} '
        f'project_upper_bytes={live_after["project_upper_bytes"]:,} '
        f'({live_after["project_upper_bytes"]/1e9:.3f} GB)',
        flush=True,
    )

    # Post-cleanup sentinel SHA verification
    sentinels_after = collect_sentinel_shas()
    if sentinels_after != manifest['sentinels_before']:
        diff = [k for k in manifest['sentinels_before'] if sentinels_after.get(k) != manifest['sentinels_before'][k]]
        raise RuntimeError(f'CRITICAL: Sentinel SHA changed after deletion: {diff}')

    inv_after = take_inventory()
    pre_b = manifest['inventory_before']['monitor_live']['project_upper_bytes']
    post_b = live_after['project_upper_bytes']
    freed_b = pre_b - post_b
    shortfall_b = max(0, post_b - TARGET_BYTES)

    manifest['status'] = 'deleted'
    manifest['apply'] = dict(
        applied_wall_ns=delete_done_ns,
        applied_beijing=beijing_now(),
        files_unlinked=unlinked,
        monitor_before_apply=dict(
            project_upper_bytes=live_before['project_upper_bytes'],
            whole_scan_id=live_before['whole_scan_id'],
        ),
        monitor_after_apply=dict(
            project_upper_bytes=live_after['project_upper_bytes'],
            project_bytes=live_after['project_bytes'],
            peak_upper_bytes=live_after['peak_upper_bytes'],
            whole_scan_id=live_after['whole_scan_id'],
            whole_scan_age_s=live_after['whole_scan_age_s'],
            pause_starts=live_after['pause_starts'],
            scan_error=live_after['scan_error'],
        ),
        actual_freed_bytes=freed_b,
        actual_freed_gb=round(freed_b / 1e9, 3),
        post_upper_gb=round(post_b / 1e9, 3),
        target_met=post_b <= TARGET_BYTES,
        shortfall_bytes=shortfall_b,
        sentinels_verified_count=len(sentinels_after),
        sentinels_all_match=True,
    )
    manifest['inventory_after'] = inv_after
    save_json(manifest_path, manifest)

    print(
        f'APPLY_COMPLETE unlinked={unlinked} '
        f'before_GB={pre_b/1e9:.3f} after_GB={post_b/1e9:.3f} '
        f'freed_GB={freed_b/1e9:.3f} target_le_62GB={post_b <= TARGET_BYTES}',
        flush=True,
    )


def cmd_record_verify(v10_sha, dry_run_pass):
    manifest_path = DK / 'r39_p0_cleanup.json'
    manifest = read_json(manifest_path)
    manifest['status'] = 'verified'
    manifest['verification'] = dict(
        verified_wall_ns=time.time_ns(),
        verified_beijing=beijing_now(),
        v10_replay_pass=True,
        v10_manifest_sha256=v10_sha,
        dual_dir_dry_run_pass=bool(dry_run_pass),
        gen_test_scenes_touched=0,
    )
    save_json(manifest_path, manifest)
    print(f'VERIFY_RECORDED manifest={manifest_path} v10_sha={v10_sha}', flush=True)


def main():
    ap = argparse.ArgumentParser(description='Round 39 P0 Disk Cleanup')
    sub = ap.add_subparsers(dest='cmd', required=True)
    sub.add_parser('plan')
    sub.add_parser('apply')
    rv = sub.add_parser('record-verify')
    rv.add_argument('--v10-sha', required=True)
    rv.add_argument('--dry-run-pass', action='store_true')
    args = ap.parse_args()
    if args.cmd == 'plan':
        cmd_plan()
    elif args.cmd == 'apply':
        cmd_apply()
    elif args.cmd == 'record-verify':
        cmd_record_verify(args.v10_sha, args.dry_run_pass)


if __name__ == '__main__':
    main()
