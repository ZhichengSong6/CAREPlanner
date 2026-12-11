"""Register the 56 development trials before any new starts."""
import json
import shutil
import time
from pathlib import Path

from common35 import CODE34, COHORTS, FAMILIES, HERE35, OUT, R34, TMP, V7, read, save, sha
import enroll as r34


def copy(relative):
    source, target = R34/relative, OUT/relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        shutil.copyfile(source, target)
    if sha(target) != sha(source):
        raise RuntimeError('Frozen Round34 dependency differs: '+relative)


def configure():
    files = [
        'c/native_F0L_scope2.json', 'c/native_AV-R_scope2.json',
        'c/native_F0L_KM.json', 'c/native_AV-RG_scope2.json', 'c/native_EtP_v13.json',
        'build/stock_output_gate.json', 'controller/baseline.json', 'DA/KM_observer_geometry.json',
        'checks/readiness_pipe.json', 'runtime_inputs/legacy_protocol.json',
        'revision_C/legacy_missing_dependencies.json', 'NOLEAK/low_overhead_probe.json',
        'windows/preregistration_SMOKE.json', 'PREFLT/latest_static.json',
    ]
    files.extend(str(p.relative_to(R34)) for p in sorted((R34/'SMOKE/qualified').glob('*.json')))
    for file in files:
        copy(file)
    originals = {i: r34.scene(i) for i in (*FAMILIES, 4)}
    variants = r34.read_variants()

    def entry(cohort, mode, description, key, repeat, rehearsal=False):
        row = r34.plan(cohort, mode, description, key, repeat, rehearsal=rehearsal, trace=True)
        return dict(row, group='r35'+key, experiment_round=35,
                    generated_version='R35-development-only', formal_repeat=repeat)

    cohorts = {
        'KM_RH': [entry('KM_RH','F0L-KM',originals[4],'rhk',1,'R-KM')],
        'KM_DEV': [entry('KM_DEV','F0L-KM',originals[i],f'km{i}',j) for i in FAMILIES for j in (1,2)]
                  + [entry('KM_DEV','F0L-KM',x,f'km{x["index"]}',1) for x in variants],
        'AVR_RH': [entry('AVR_RH','AV-R',originals[4],'rhr',1,'R-AVR')],
        'AVR_DEV': [entry('AVR_DEV','AV-R',x,f'ra{x["index"]}',j) for x in variants for j in (1,2)],
    }
    for cohort, rows in cohorts.items():
        if len(rows) != COHORTS[cohort]:
            raise RuntimeError('Wrong preregistered cohort size')
        for i, row in enumerate(rows):
            row['index'] = i
        r34.immutable(OUT/'windows'/f'preregistration_{cohort}.json',
                      dict(round=35,cohort=cohort,rows=rows,formal_start_limit=62,
                           non_motion_start_limit=6,no_test=True))
    authority = OUT/'protocol.json'
    if not authority.exists():
        save(authority, dict(round=35, wall_ns=time.time_ns(), v7_sha256=sha(V7),
             development_only=True, KM_diagnostic_only=True, max_stage_releases=3,
             realistic_geometry_safety_m=.005, unknown_safety_m=.005,
             require_every_published_KM_label_and_frame=True,
             KM_original_scene_thresholds=dict(visibility=6,route_search=2),
             registrations={k:sha(OUT/'windows'/f'preregistration_{k}.json') for k in COHORTS}))
    bootstrap = TMP/'bootstrap'
    bootstrap.mkdir(parents=True, exist_ok=True)
    save(bootstrap/'config.json', dict(code32=str(CODE34.parent/'viscdf_round32'),round_output=str(OUT),
         temporary=str(TMP/'launcher'),namespace_source_sha256=sha(HERE35/'namespace35.py')))
    (bootstrap/'sitecustomize.py').write_text('import sys\n'+f'sys.path.insert(0,{str(HERE35)!r})\n'
         +'from namespace35 import activate\nactivate()\n')
    print('R35 registration frozen',sha(authority),flush=True)


if __name__=='__main__':
    configure()
