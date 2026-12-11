"""Rebuild the paper tables without modifying the 94 frozen Round 35 files."""
from pathlib import Path
import shutil

from common36 import OUT, V8, read, save, sha

TABLES={
    'four_arm_pairs': 'ABL/pairs.json',
    'historical_holds': 'HOLD/round35_early.json',
    'current_holds': 'HOLD/current.json',
    'retained_score_agreement': 'SCORE/retained_receipt_pilot.json',
    'H1_rejections': 'H1/rejections.json',
    'H2_known_segments': 'H2/known_segment_checks.json',
    'H2_online_visibility': 'H2/online_visibility.json',
    'H2_native_motion_fixture': 'H2/native_motion_fixture.json',
    'KMR_diagnostic': 'KMR/results.json',
    'F3_search': 'F3/results.json',
    'AV_G_rehearsal': 'qualification/R36_AV-G.json',
    'synchronous_order': 'DR/ablations_order.json',
    'synchronous_statistics_protocol': 'DR/analysis.json',
}


def build():
    baseline=read(V8)
    if len(baseline['outputs'])!=94 or baseline['missing']:
        raise RuntimeError('Round 35 frozen manifest is incomplete')
    destination=OUT/'PKG/v9'
    files=[]
    for row in baseline['outputs']:
        source=Path(row['file'])
        if sha(source)!=row['sha256']:
            raise RuntimeError('Protected Round 35 output changed')
        target=destination/'v8'/source.relative_to(V8.parent)
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(source,target)
        files.append(dict(name='v8/'+row['name'],file=str(target),sha256=row['sha256']))
    missing=[]
    for metric,rel in TABLES.items():
        source=OUT/rel
        if not source.is_file():
            missing.append(metric)
            continue
        target=destination/(metric+'.json')
        shutil.copyfile(source,target)
        files.append(dict(name=metric,file=str(target),sha256=sha(source)))
    if any(sha(row['file'])!=row['sha256'] for row in files):
        raise RuntimeError('Reconstructed Round 36 paper package failed SHA verification')
    save(destination/'manifest.json',dict(version='v9', v8_manifest_sha256=sha(V8),
          originals_preserved=94, outputs=files, missing=missing, scientific_scope=[
              'No application of any test layout',
              'Recorded retrospective score subset, not a complete online AV-O3 replay',
              'Spatial H2 checks, not a complete native wire-certification chain',
              'F3 online-map arm snapshots unavailable; no guessed map substitution',
          ]))
    print('V9',len(files),sha(destination/'manifest.json'),missing,flush=True)


if __name__=='__main__':
    build()
