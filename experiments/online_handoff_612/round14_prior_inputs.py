"""Extract exact native startup cell sets and recorded ray streams, never round their size."""
from pathlib import Path
from zipfile import ZipFile
import argparse,json
import numpy as np
from audit_mount_envelope import open_bag
from score_hard_floor import states_from_point_grid
from monitor_grid_replay import GRID,states_from_grid
from audit_initial_prior import geometric_memberships
from compute_fixed_mount_mask import RobotGeometry
from slow_motion_attribution import archive_case,messages
from run_round8_regression import STUDY,load,save
from ray_evidence import array

TAGS=('c623xf1014e1retry2','c623xf1014e2retry1','c623xf1014e3')
POINT='/care_planner/confidence_map/points';VALID='/care_planner/perception/valid_interval_tof_rays'


def prepare(root):
    import rosbag,yaml
    out=root/STUDY/'612_round14/p1';out.mkdir(parents=True,exist_ok=True)
    baseline='c623m0l014e1retry1';small=None
    case,arc,_=archive_case(root,baseline);receipt=load(case/'baseline/runs'/(baseline+'.json'))
    arm=receipt['result']['benchmark_window']['start_ros_ns']
    with ZipFile(arc) as z,open_bag(z.read('run/geometry_observations.bag')) as bag:
        for topic,msg,_ in bag.read_messages(topics=[POINT,GRID]):
            if msg.header.stamp.to_nsec()>arm:break
            state=states_from_grid(msg) if topic==GRID else states_from_point_grid(msg)
            if (state==1).sum()==291:small=state==1
    if small is None:raise ValueError('Missing actual native 291 startup set')
    rows=[]
    for tag in TAGS:
        dest=out/tag;dest.mkdir(exist_ok=True)
        if (dest/'inputs.json').exists():rows.append(load(dest/'inputs.json'));continue
        case,arc,_=archive_case(root,tag);receipt=load(case/'baseline/runs'/(tag+'.json'))
        clock=receipt['result']['benchmark_window'];arm=clock['start_ros_ns'];end=clock['end_ros_ns']
        large=None;packets=0;final_count=None
        with ZipFile(arc) as z:
            summaries=list(messages(z,'e3_summary'))
            final_count=max(int(row['ray_packet_count']) for t,row in summaries if arm<=t<=end)
            with open_bag(z.read('run/geometry_observations.bag')) as bag,rosbag.Bag(str(dest/'validated.bag'),'w',compression='lz4') as output:
                for topic,msg,t in bag.read_messages(topics=[POINT,VALID]):
                    stamp=msg.header.stamp.to_nsec()
                    if topic==POINT and stamp<=arm:
                        state=states_from_point_grid(msg)
                        if (state==1).sum()==1227:large=state==1
                    if topic==VALID and arm<=stamp<=end:
                        output.write(VALID,msg,t);packets+=1
        if large is None:raise ValueError('No native 1227 startup map '+tag)
        if (small&~large).any() or (large&~small).sum()!=936:raise ValueError('Unexpected native prior nesting')
        np.savez_compressed(dest/'native_priors.npz',small=small,large=large,extra=large&~small,
            q0=np.asarray(clock['first_measured_q']),arm_ns=arm,end_ns=end)
        row=dict(tag=tag,source_archive=str(arc),source_runtime=str(case/'baseline/fixed/runtime'),
            native_small_cells=int(small.sum()),native_large_cells=int(large.sum()),extra_cells=int((large&~small).sum()),
            recorded_valid_packets=packets,native_final_packet_count=final_count,
            packet_count_agreement=packets==final_count,arm_ns=arm,end_ns=end)
        save(dest/'inputs.json',row);rows.append(row);print(row,flush=True)
    save(out/'inputs.json',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);a=p.parse_args();prepare(a.workspace)
