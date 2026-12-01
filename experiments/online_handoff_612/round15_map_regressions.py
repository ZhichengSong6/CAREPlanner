"""Count FREE-to-UNKNOWN transitions in each recorded native effective grid."""
import argparse
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from audit_mount_envelope import open_bag
from monitor_grid_replay import states_from_grid
from score_hard_floor import POINT_GRID,states_from_point_grid
from run_round8_regression import STUDY,load,save


def analyze(root):
    out=root/STUDY/'612_round15';reports=[]
    for window in load(out/'reply_data.json'):
        tag=window['tag'];dest=out/'regressions'/(tag+'.json')
        if dest.exists():reports.append(load(dest));continue
        evidence=load(out/'evidence'/tag/'summary.json')
        if evidence['missing_native_map']:
            result=dict(tag=tag,unique_cells=None,events=None,reason='Native map was not recorded; packet union is not substituted.')
        else:
            clock=load(out/window['series']/'timing'/tag/'task_clock.json');lo=clock['arm_clock_ns'];hi=lo+60_000_000_000;previous=None;changed=None;events=frames=0
            cache=out/'cache'/(tag+'_grids.npz')
            if cache.exists() and evidence['map_topic']=='/care_planner/confidence_map/tracking_evidence':
                data=np.load(cache);iterator=zip(data['stamps'],data['states'])
                for at,state in iterator:
                    if at>hi:break
                    if previous is not None and at>=lo:
                        back=(previous==1)&(state==0);events+=int(back.sum());changed=back if changed is None else changed|back;frames+=1
                    previous=state
            else:
                rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';archive=next(rt.glob('*live_'+tag+'.zip'));topic=evidence['map_topic']
                with ZipFile(archive) as z:
                    with open_bag(z.read('run/geometry_observations.bag')) as bag:
                        for _,m,_ in bag.read_messages(topics=[topic]):
                            at=m.header.stamp.to_nsec()
                            if at>hi:break
                            state=states_from_point_grid(m) if topic==POINT_GRID else states_from_grid(m)
                            if previous is not None and at>=lo:
                                back=(previous==1)&(state==0);events+=int(back.sum());changed=back if changed is None else changed|back;frames+=1
                            previous=state
            if not frames:raise ValueError('No comparable native grid frames: '+tag)
            result=dict(tag=tag,unique_cells=int(changed.sum()),events=events,compared_frames=frames,
                scope='Transitions between recorded published native effective grids; not an inferred internal mapper-write history.')
        save(dest,result);reports.append(result);print(result,flush=True)
    save(out/'regressions/summary.json',dict(windows=reports))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);analyze(p.parse_args().workspace)
