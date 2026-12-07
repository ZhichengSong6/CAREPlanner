"""Review actual prearm CLI abort without inventing a bootstrapped window."""
import numpy as np
from round26_common import *

def run(tag):
    folder=OUT/'windows'/tag;classification=json.loads((folder/'launch_classification.json').read_text())
    if classification['arm_count']!=0:raise RuntimeError('Prearm-only review')
    from command_proof import WIRE
    files=[];motion=negative=0
    for path in sorted((folder/'command_audit').glob('commands_*.bin')):
        a=np.fromfile(path,WIRE)
        if path.stat().st_size%WIRE.itemsize or(len(a)and(a['seq'][0]!=1 or np.any(np.diff(a['seq'].astype(np.int64))!=1))):raise RuntimeError('Emitter sequence gap')
        motion+=int(np.count_nonzero((a['stage']==2)&(a['kind']==1)))
        negative+=int(np.count_nonzero((a['stage']==9)&(a['kind']==4)))
        files.append(dict(file=str(path),sha256=sha(path),records=len(a)))
    physical=np.memmap(folder/'physics.bin',dtype=np.dtype([('ns','<i8'),('states','<f8',28),('contacts','<u4')]),mode='r')
    if not len(physical):raise RuntimeError('No physical evidence')
    contacts=int(np.count_nonzero(physical['contacts']))
    if not files or motion or negative or contacts:raise RuntimeError('Prearm review failed')
    prepared=json.loads((folder/'prepared.json').read_text());private=Path(prepared['folder'])
    runtime=private/'baseline/fixed/runtime';attempt=runtime/'outputs/cdf_model_ab'/(tag+'_attempt.json')
    native=json.loads(attempt.read_text());first=native['guard_failure_first_snapshot'];g=first['guard']
    if not g['finished']or g['armed']or g['tripped']:raise RuntimeError('Unexpected guard state')
    if(folder/'bootstrap.json').exists()or(folder/'initial_native_state.npy').exists():raise RuntimeError('Use saved-bootstrap reviewer when available')
    from stop_archive import diagnostic_path
    if diagnostic_path(folder).exists()or(OUT/'online_stop.json').exists():raise RuntimeError('A stop marker needs its separate release procedure')
    frozen=STUDY/'612_round21/online_stop.json'
    if sha(frozen)!='f584b71109a29554f3c0c8e2f444772a3acbebe9a8c4cea59914b162c2ec6b4d':raise RuntimeError('612 stop changed')
    save(folder/'prearm_graph_abort_review.json',dict(tag=tag,passed=True,arm_count=0,
        planner_original_commands_total=motion,planner_motion_commands_after_arm=0,native_predicted_below_h=negative,
        contacts=contacts,physics_frames=len(physical),d_min_m=None,
        distance_scope='No arm and no completed bootstrap snapshot. No task-window clearance is invented; the post-arm interval is empty.',
        maximum_prearm_joint_deviation_rad=g['maximum_prearm_joint_deviation_rad'],
        guard_heartbeat_age_s=first['owner_monotonic_s']-g['heartbeat_monotonic_s'],
        failure_trigger='finished=true during launcher cleanup, not a stale heartbeat',
        no_stop_marker_to_release=True,protected612_stop_sha256=sha(frozen),full_raw_retained=True,
        evidence=files+[dict(file=str(path),sha256=sha(path))for path in(folder/'physics.bin',attempt,folder/'launch_classification.json')],
        readiness_fixture_sha256=sha(OUT/'checks/readiness_pipe.json'),
        historical_errno_not_recorded=True,no_experiment_result_retry=True))
    print('Prearm graph abort independently reviewed: arm0/original0/contacts0; no clearance fabricated; no marker cleared',flush=True)

if __name__=='__main__':
    from host_control import paused_GEN
    with paused_GEN('Original prearm CLI-abort producer review; no task start'):
        with allocation('Review no-arm node-list facility failure'):run(__import__('sys').argv[1])
