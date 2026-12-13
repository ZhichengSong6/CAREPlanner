"""Round 39 isolated launch namespace, frozen manifest verification, TESTLOG init, and disk gate setup."""
import argparse
import importlib.abc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import ModuleType

VALID_COHORTS = (
    'CAND_AVR_RH',
    'CAND_AVO3S_RH',
    'CAND_AVG_RH',
    'ETP_QUAL',
    'TEST_R1',
    'TEST_R2',
    'SMOKE',
)

_PREARM_OLD_DISK_LINE = (
    "        budget=d['project_upper_bytes'] is not None "
    "and d['project_upper_bytes']+14e9<=100e9 and d['project_upper_bytes']<=92e9"
)
_PREARM_NEW_DISK_LINE = (
    "        budget=d['project_upper_bytes'] is not None "
    "and d['project_upper_bytes']+8e9<=100e9 and d['project_upper_bytes']<98e9"
)


class Round39PrearmDiskGate(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Apply Round 39's 8 GB disk reserve (<=92 GB / <98 GB hard stop) to round22_prearm without mutating R32."""

    def __init__(self, original: Path):
        self.original = Path(original)

    def find_spec(self, fullname, path=None, target=None):
        if fullname == 'round22_prearm':
            return importlib.util.spec_from_file_location(fullname, self.original, loader=self)
        return None

    def create_module(self, spec):
        return None

    def exec_module(self, module):
        source = self.original.read_text(encoding='utf-8')
        if source.count(_PREARM_OLD_DISK_LINE) != 1:
            raise RuntimeError('Unexpected round22_prearm disk gate line; fail-closed')
        revised = source.replace(_PREARM_OLD_DISK_LINE, _PREARM_NEW_DISK_LINE, 1)
        module.__dict__['_round39_disk_gate_active'] = True
        module.__dict__['_round39_disk_reserve_bytes'] = 8_000_000_000
        module.__dict__['_round39_disk_hard_stop_bytes'] = 98_000_000_000
        exec(compile(revised, str(self.original), 'exec'), module.__dict__)


def activate():
    config = os.environ.get('CARE_ROUND39_LAUNCH_CONFIG')
    if not config:
        return
    settings = json.loads(Path(config).read_text())
    original = Path(settings['code32'])
    spec = importlib.util.spec_from_file_location('paths_config31', original / 'paths_config31.py')
    paths = importlib.util.module_from_spec(spec)
    sys.modules['paths_config31'] = paths
    spec.loader.exec_module(paths)
    paths.OUT = Path(settings['round_output'])
    paths.TMP = Path(settings['temporary'])
    if paths.OUT.name != 'viscdf_round39':
        raise RuntimeError('Wrong output namespace for Round 39')
    os.environ['CARE_ROUND34_NAMESPACE_ACTIVE'] = '1'
    os.environ['CARE_ROUND39_NAMESPACE_ACTIVE'] = '1'
    here = Path(__file__).resolve().parent
    sys.path[:0] = [
        str(here),
        str(here.parent / 'viscdf_round38'),
        str(here.parent / 'viscdf_round37'),
        str(here.parent / 'viscdf_round36'),
        str(here.parent / 'viscdf_round35'),
        str(here.parent / 'viscdf_round34'),
        str(original / 'harness'),
        str(original),
        str(paths.WORKTREE / 'experiments/viscdf_round22/harness'),
    ]
    sys.path.extend(
        str(p)
        for p in (
            paths.LEGACY_CHECKOUT / 'scripts',
            paths.LEGACY_CHECKOUT / 'experiments/online_handoff_612',
        )
    )

    def registration_file(cohort):
        if cohort not in VALID_COHORTS:
            raise RuntimeError(f'Unqualified Round 39 cohort: {cohort}')
        return paths.OUT / 'windows' / f'preregistration_{cohort}.json'

    def register(cohort=None):
        return json.loads(registration_file(cohort or os.environ['CARE_ROUND25_COHORT']).read_text())['rows']

    registrar = ModuleType('register_windows')
    registrar.register = register
    registrar.registration_file = registration_file
    sys.modules['register_windows'] = registrar

    hm_spec = importlib.util.spec_from_file_location(
        'host_metrics', here.parent / 'viscdf_round36' / 'host_metrics.py'
    )
    hm_mod = importlib.util.module_from_spec(hm_spec)
    sys.modules['host_metrics'] = hm_mod
    hm_spec.loader.exec_module(hm_mod)

    if not any(isinstance(finder, Round39PrearmDiskGate) for finder in sys.meta_path):
        sys.meta_path.insert(0, Round39PrearmDiskGate(original / 'harness' / 'round22_prearm.py'))


def init_round39():
    """Initialize STUDY/viscdf_round39 namespace, frozen manifests, LC/round39.json, TESTLOG, and bootstrap."""
    from common39 import (
        CODE,
        DISK_HARD_STOP_BYTES,
        DISK_LIMIT_BYTES,
        DISK_MAX_PRELAUNCH_BYTES,
        DISK_RESERVE_BYTES,
        FORMAL_LIMIT,
        NONFORMAL_LIMIT,
        OUT,
        R34,
        R35,
        R36,
        R37,
        R38,
        TESTLOG_PATH,
        TMP,
        V8,
        beijing_now,
        copy_verified,
        init_testlog,
        read,
        save,
        sha,
    )

    # 1. Verify & copy frozen manifests + deployment receipts into STUDY/viscdf_round39/
    expected_prefixes = {
        'c/native_F0L_scope2.json': '34d54e81',
        'c/native_AV-R_scope2.json': 'cc0d8d23',
        'c/native_AV-G_scope2.json': 'd932f360',
        'c/native_AV-RG_scope2.json': 'fa24499e',
        'c/native_AV-O3S_scope2.json': 'e10b304c',
        'c/native_F0L_KM.json': 'c323826a',
        'c/native_EtP_v13.json': 'f80a1541',
        'c/native_EtP_v14.json': '9fbc39e8',
        'c/native_F3ap_scope2.json': '22cdd037',
    }
    # Map relative destination -> authoritative frozen source
    reference_sources = {
        'c/native_F0L_scope2.json': R38 / 'c/native_F0L_scope2.json',
        'c/native_AV-R_scope2.json': R38 / 'c/native_AV-R_scope2.json',
        'c/native_AV-G_scope2.json': R38 / 'c/native_AV-G_scope2.json',
        'c/native_AV-RG_scope2.json': R35 / 'c/native_AV-RG_scope2.json',
        'c/native_AV-O3S_scope2.json': R36 / 'c/native_AV-O3S_scope2.json',
        'c/native_F0L_KM.json': R38 / 'c/native_F0L_KM.json',
        'c/native_EtP_v13.json': R34 / 'c/native_EtP_v13.json',
        'c/native_EtP_v14.json': R34 / 'c/native_EtP_v14.json',
        'c/native_F3ap_scope2.json': R38 / 'c/native_F3ap_scope2.json',
        'controller/baseline.json': R38 / 'controller/baseline.json',
        'build/stock_output_gate.json': R38 / 'build/stock_output_gate.json',
        'checks/readiness_pipe.json': R38 / 'checks/readiness_pipe.json',
        'runtime_inputs/legacy_protocol.json': R38 / 'runtime_inputs/legacy_protocol.json',
        'revision_C/legacy_missing_dependencies.json': R38 / 'revision_C/legacy_missing_dependencies.json',
        'NOLEAK/low_overhead_probe.json': R38 / 'NOLEAK/low_overhead_probe.json',
        'windows/preregistration_SMOKE.json': R38 / 'windows/preregistration_SMOKE.json',
        'PREFLT/latest_static.json': R38 / 'PREFLT/latest_static.json',
        'DA/KM_observer_geometry.json': R38 / 'DA/KM_observer_geometry.json',
    }
    smoke_files = sorted(str(p.relative_to(R38)) for p in (R38 / 'SMOKE/qualified').glob('*.json'))
    if len(smoke_files) != 16:
        raise RuntimeError(f'Expected 16 qualified smoke receipts in R38, found {len(smoke_files)}')
    for rel in smoke_files:
        reference_sources[rel] = R38 / rel

    copied_hashes = {}
    for rel, src in reference_sources.items():
        digest = copy_verified(src, OUT / rel)
        # Cross-check against R37/R36 where earlier rounds also hold the identical frozen artifact
        for prev in (R37, R36):
            if (prev / rel).is_file() and sha(prev / rel) != digest:
                raise RuntimeError(f'Frozen reference drift between {prev.name} and {src.parent.parent.name} for {rel}')
        if rel in expected_prefixes and not digest.startswith(expected_prefixes[rel]):
            raise RuntimeError(f'Frozen manifest prefix mismatch for {rel}: {digest}')
        copied_hashes[rel] = digest

    # Verify controller baseline fingerprint prefix
    ctrl_doc = read(OUT / 'controller/baseline.json')
    ctrl_fp = str(ctrl_doc.get('fingerprint') or '')
    if not ctrl_fp.startswith('eb5c9ab8'):
        raise RuntimeError(f'Frozen controller fingerprint mismatch: {ctrl_fp}')

    # 2. Verify protected v8, v9, v10 manifests intact
    pkg_manifests = {
        'v8': (V8, 94),
        'v9': (R36 / 'PKG/v9/manifest.json', 104),
        'v10': (R36 / 'PKG/v10/manifest.json', 120),
    }
    pkg_summary = {}
    for name, (mpath, expected_n) in pkg_manifests.items():
        rows = read(mpath)['outputs']
        if len(rows) != expected_n or any(sha(r['file']) != r['sha256'] for r in rows):
            raise RuntimeError(f'Protected {name} manifest verification failed ({mpath})')
        pkg_summary[name] = dict(qualified=True, files=len(rows), manifest=str(mpath), manifest_sha256=sha(mpath))
    save(OUT / 'DK/v8_verified.json', dict(qualified=True, files=pkg_summary['v8']['files'], manifest_sha256=sha(V8)))
    save(
        OUT / 'DK/protected_pkgs_verified.json',
        dict(wall_ns=time.time_ns(), beijing_time=beijing_now(), all_ok=True, packages=pkg_summary),
    )

    # 3. Initialize launch counter LC/round39.json (only if not already created; never clobber live counts)
    lc_path = OUT / 'LC/round39.json'
    if not lc_path.exists():
        save(
            lc_path,
            dict(
                formal=0,
                nonformal=0,
                pending=0,
                motion_emitting_formal=0,
                native_non_motion=0,
                formal_limit=FORMAL_LIMIT,
                nonformal_limit=NONFORMAL_LIMIT,
                initialized_wall_ns=time.time_ns(),
                initialized_beijing=beijing_now(),
            ),
        )

    # 4. Initialize self-release counters (reset to 0 per stage P0..P5, max_per_stage = 3)
    sr_path = OUT / 'DR/self_release_counters.json'
    if not sr_path.exists():
        save(
            sr_path,
            dict(
                round=39,
                max_per_stage=3,
                counters=dict(P0=0, P1=0, P2=0, P3=0, P4=0, P5=0),
                wall_ns=time.time_ns(),
                beijing_time=beijing_now(),
            ),
        )

    # 5. Initialize TESTLOG/test_file_access.jsonl (zero test files touched)
    testlog = init_testlog(TESTLOG_PATH)

    # 6. Create isolated Round 39 bootstrap directory in .runtime_tmp/viscdf_round39/bootstrap
    boot = TMP / 'bootstrap'
    boot.mkdir(parents=True, exist_ok=True)
    save(
        boot / 'config.json',
        dict(
            code32=str(CODE.parent / 'viscdf_round32'),
            round_output=str(OUT),
            temporary=str(TMP / 'launcher'),
        ),
    )
    (boot / 'sitecustomize.py').write_text(
        f'import sys\nsys.path.insert(0, {str(CODE)!r})\nfrom namespace39 import activate\nactivate()\n',
        encoding='utf-8',
    )

    # 7. Record Round 39 protocol receipt
    save(
        OUT / 'protocol.json',
        dict(
            round=39,
            wall_ns=time.time_ns(),
            beijing_time=beijing_now(),
            no_test_data_access_at_init=True,
            formal_limit=FORMAL_LIMIT,
            nonformal_limit=NONFORMAL_LIMIT,
            max_stage_self_releases=3,
            disk_limit_bytes=DISK_LIMIT_BYTES,
            disk_reserve_bytes=DISK_RESERVE_BYTES,
            disk_max_prelaunch_bytes=DISK_MAX_PRELAUNCH_BYTES,
            disk_hard_stop_bytes=DISK_HARD_STOP_BYTES,
            valid_cohorts=list(VALID_COHORTS),
            v8_manifest_sha256=sha(V8),
            protected_packages=pkg_summary,
            controller_fingerprint=ctrl_fp,
            frozen_references_sha256=copied_hashes,
            testlog_path=str(testlog),
            bootstrap_dir=str(boot),
        ),
    )
    print(
        'R39_NAMESPACE_READY',
        OUT,
        'frozen_refs=',
        len(copied_hashes),
        'LC=',
        read(lc_path),
        'TESTLOG=',
        testlog,
        flush=True,
    )


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Round 39 namespace setup')
    ap.add_argument('--init', action='store_true', help='Initialize STUDY/viscdf_round39 namespace & manifests')
    args = ap.parse_args()
    if args.init:
        init_round39()
