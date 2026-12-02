"""Score retained F request-receipt windows against the strict diagnostic shadow."""
import argparse
from pathlib import Path
from zipfile import ZipFile
from run_round8_regression import STUDY,load,save
from score_hard_floor import score
from round16_evidence import archive
from audit_mount_envelope import open_bag
from monitor_grid_replay import states_from_grid

def run(root):
    out=root/STUDY/'612_round16';table=Path(load(root/STUDY/'612_round10/j1/i3a/deployment.json')['approved_unified_file'])
    for tag in ['c626fv014e'+str(i) for i in (1,2,3)]:
        clock=load(out/'f_verified/timing'/tag/'task_clock.json');lo=clock['arm_clock_ns'];topic='/care_planner/confidence_map/tracking_strict_shadow';dest=out/'strict'/tag;dest.mkdir(parents=True,exist_ok=True)
        result=score(root,tag,dest,table,grid_topic=topic,interval_ns=(lo,lo+60_000_000_000));print(tag,'strict',result['d_min_m'],flush=True)
        last={};topics=['/care_planner/confidence_map/tracking_evidence',topic]
        with ZipFile(archive(root,tag)) as z:
            with open_bag(z.read('run/geometry_observations.bag')) as bag:
                for name,msg,_ in bag.read_messages(topics=topics):
                    at=msg.header.stamp.to_nsec();state=states_from_grid(msg)
                    for sec in (.5,1.,5.):
                        if at<=lo+round(sec*1e9):last[(name,str(sec))]=dict(map_ns=at,free_cells=int((state==1).sum()),occupied_cells=int((state==2).sum()))
        save(dest/'map_checkpoints.json',{name:{str(sec):last.get((name,str(sec))) for sec in (.5,1.,5.)} for name in topics})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
