"""Explicit diagnostic-only physics pacing; geometry and integration step stay unchanged."""
import re
from run_round8_regression import digest,save


def paced_world(source,rate):
    if not 0.<rate<=1000.:raise ValueError('diagnostic update rate outside (0,1000] Hz')
    step=re.findall(r'<max_step_size>\s*([^<]+)\s*</max_step_size>',source)
    if len(step)!=1 or float(step[0])!=.001:raise ValueError('Expected unchanged 1 ms physics integration step')
    pattern=r'(<real_time_update_rate>)\s*[^<]+\s*(</real_time_update_rate>)'
    if len(re.findall(pattern,source))!=1:raise ValueError('Expected one physics update-rate field')
    return re.sub(pattern,lambda m:m[1]+format(rate,'.17g')+m[2],source)


def install(runtime,configurations,scenes,row,controls):
    from pathlib import Path
    if not row.get('diagnostic'):raise ValueError('Every Round15 window must be diagnostic')
    controls['environment']['CARE_ROUND15_DIAGNOSTICS']='true'
    if row.get('diagnostic_grid'):controls['environment']['CARE_TRACKING_GRID_DIAGNOSTICS']='true'
    if row.get('host_probe'):
        controls['environment'].update(CARE_DIAGNOSTIC_HOST_PROBE='true',CARE_DIAGNOSTIC_IDLE=str(bool(row.get('idle'))).lower(),CARE_REQUEST_INVARIANT='true',CARE_GCDF_REVIEW_PRIORITY='true',CARE_SOLVER_MARGIN_CONSISTENT='true')
    if row.get('restore_groups'):
        from round15_bisect import restored_flags
        controls['environment'].update(row.get('matched_baseline_flags',{}))
        controls['environment'].update(restored_flags(row['restore_groups']))
        controls['environment']['CARE_DIAGNOSTIC_RESTORE_GROUPS']=','.join(row['restore_groups'])
    rate=row.get('physics_rate_hz')
    if rate is None:return
    world=Path(scenes['configurations'][row['scene']]['world'])
    source=world.read_text();target=runtime/'round15/paced_empty.world';target.parent.mkdir(parents=True,exist_ok=True)
    target.write_text(paced_world(source,float(rate)))
    config=scenes['configurations'][row['scene']]
    config.update(world=str(target),world_sha256=digest(target))
    save(configurations,scenes)
    controls['environment']['CARE_DIAGNOSTIC_PHYSICS_RATE_HZ']=str(rate)
    save(target.with_suffix('.receipt.json'),dict(original_world=str(world),original_sha256=digest(world),
        paced_world=str(target),paced_sha256=digest(target),integration_step_s=.001,maximum_update_hz=rate,
        only_difference='real_time_update_rate'))
