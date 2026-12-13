"""Round 38 isolated launch namespace, frozen manifest verification, and disk gate setup."""
import argparse
import importlib.abc
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from types import ModuleType

VALID_COHORTS = ('F3A_RH', 'F3AP_RH', 'F3ABP_RH', 'P3_CONF', 'SMOKE')

_PREARM_OLD_DISK_LINE = (
    "        budget=d['project_upper_bytes'] is not None "
    "and d['project_upper_bytes']+14e9<=100e9 and d['project_upper_bytes']<=92e9"
)
_PREARM_NEW_DISK_LINE = (
    "        budget=d['project_upper_bytes'] is not None "
    "and d['project_upper_bytes']+8e9<=100e9 and d['project_upper_bytes']<98e9"
)


class Round38PrearmDiskGate(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Apply Round 38's 8 GB disk reserve (<=92 GB / <98 GB hard stop) to round22_prearm without mutating R32."""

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
        module.__dict__['_round38_disk_gate_active'] = True
        module.__dict__['_round38_disk_reserve_bytes'] = 8_000_000_000
        module.__dict__['_round38_disk_hard_stop_bytes'] = 98_000_000_000
        exec(compile(revised, str(self.original), 'exec'), module.__dict__)


def activate():
    config = os.environ.get('CARE_ROUND38_LAUNCH_CONFIG')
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
    if paths.OUT.name != 'viscdf_round38':
        raise RuntimeError('Wrong output namespace for Round 38')
    os.environ['CARE_ROUND34_NAMESPACE_ACTIVE'] = '1'
    os.environ['CARE_ROUND38_NAMESPACE_ACTIVE'] = '1'
    here = Path(__file__).resolve().parent
    sys.path[:0] = [
        str(here),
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
            raise RuntimeError(f'Unqualified Round 38 cohort: {cohort}')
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

    if not any(isinstance(finder, Round38PrearmDiskGate) for finder in sys.meta_path):
        sys.meta_path.insert(0, Round38PrearmDiskGate(original / 'harness' / 'round22_prearm.py'))


def init_round38():
    """Initialize STUDY/viscdf_round38 namespace, frozen manifests, LC/round38.json, and bootstrap."""
    from common38 import (
        CODE,
        DISK_HARD_STOP_BYTES,
        DISK_LIMIT_BYTES,
        DISK_MAX_PRELAUNCH_BYTES,
        DISK_RESERVE_BYTES,
        FORMAL_LIMIT,
        NONFORMAL_LIMIT,
        OUT,
        R36,
        R37,
        TMP,
        V8,
        beijing_now,
        copy_verified,
        read,
        save,
        sha,
    )

    # 1. Verify frozen manifests + Round 37 F3a/F3b/F3ab + deployment receipts into R38
    expected_prefixes = {
        'c/native_F0L_scope2.json': '34d54e81',
        'c/native_AV-R_scope2.json': 'cc0d8d23',
        'c/native_AV-G_scope2.json': 'd932f360',
        'c/native_F0L_KM.json': 'c323826a',
        'c/native_F3a_scope2.json': '285fda06',
        'c/native_F3b_scope2.json': 'e3cfd882',
        'c/native_F3ab_scope2.json': '7d7ff544',
    }
    references = [
        'c/native_F0L_scope2.json',
        'c/native_AV-R_scope2.json',
        'c/native_AV-G_scope2.json',
        'c/native_F0L_KM.json',
        'c/native_F3a_scope2.json',
        'c/native_F3b_scope2.json',
        'c/native_F3ab_scope2.json',
        'controller/baseline.json',
        'build/stock_output_gate.json',
        'checks/readiness_pipe.json',
        'runtime_inputs/legacy_protocol.json',
        'revision_C/legacy_missing_dependencies.json',
        'NOLEAK/low_overhead_probe.json',
        'windows/preregistration_SMOKE.json',
        'PREFLT/latest_static.json',
        'DA/KM_observer_geometry.json',
    ]
    smoke_files = sorted(str(p.relative_to(R37)) for p in (R37 / 'SMOKE/qualified').glob('*.json'))
    if len(smoke_files) != 16:
        raise RuntimeError(f'Expected 16 qualified smoke receipts in R37, found {len(smoke_files)}')
    references.extend(smoke_files)

    copied_hashes = {}
    for rel in references:
        src = R37 / rel
        digest = copy_verified(src, OUT / rel)
        # Cross-check against R36 where R36 also holds the frozen artifact
        if (R36 / rel).is_file() and sha(R36 / rel) != digest:
            raise RuntimeError(f'Frozen reference drift between R36 and R37 for {rel}')
        if rel in expected_prefixes and not digest.startswith(expected_prefixes[rel]):
            raise RuntimeError(f'Frozen manifest prefix mismatch for {rel}: {digest}')
        copied_hashes[rel] = digest

    # 2. Verify protected v8 manifest intact
    v8_rows = read(V8)['outputs']
    if len(v8_rows) != 94 or any(sha(r['file']) != r['sha256'] for r in v8_rows):
        raise RuntimeError('Protected v8 manifest verification failed')
    save(OUT / 'DK/v8_verified.json', dict(qualified=True, files=len(v8_rows), manifest_sha256=sha(V8)))

    # 3. Initialize launch counter LC/round38.json (only if not already created; never clobber live counts)
    lc_path = OUT / 'LC/round38.json'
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

    # 4. Initialize self-release counters (reset to 0 per stage, cap = 3 per stage)
    sr_path = OUT / 'DR/self_release_counters.json'
    if not sr_path.exists():
        save(
            sr_path,
            dict(
                round=38,
                max_per_stage=3,
                counters=dict(P1=0, P2=0, P3=0, P4=0, P5=0),
                wall_ns=time.time_ns(),
                beijing_time=beijing_now(),
            ),
        )

    # 5. Create isolated Round 38 bootstrap directory in .runtime_tmp/viscdf_round38/bootstrap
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
        f'import sys\nsys.path.insert(0, {str(CODE)!r})\nfrom namespace38 import activate\nactivate()\n',
        encoding='utf-8',
    )

    # 6. Record Round 38 protocol receipt
    save(
        OUT / 'protocol.json',
        dict(
            round=38,
            wall_ns=time.time_ns(),
            beijing_time=beijing_now(),
            development_only=True,
            no_test_data_access=True,
            formal_limit=FORMAL_LIMIT,
            nonformal_limit=NONFORMAL_LIMIT,
            max_stage_self_releases=3,
            disk_limit_bytes=DISK_LIMIT_BYTES,
            disk_reserve_bytes=DISK_RESERVE_BYTES,
            disk_max_prelaunch_bytes=DISK_MAX_PRELAUNCH_BYTES,
            disk_hard_stop_bytes=DISK_HARD_STOP_BYTES,
            valid_cohorts=list(VALID_COHORTS),
            v8_manifest_sha256=sha(V8),
            frozen_references_sha256=copied_hashes,
            bootstrap_dir=str(boot),
        ),
    )
    print('R38_NAMESPACE_READY', OUT, 'frozen_refs=', len(copied_hashes), 'LC=', read(lc_path), flush=True)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description='Round 38 namespace setup')
    ap.add_argument('--init', action='store_true', help='Initialize STUDY/viscdf_round38 namespace & manifests')
    args = ap.parse_args()
    if args.init:
        init_round38()
