"""Range-matched clip equivalence with a registered finite-pixel supplement."""
import argparse,fcntl
from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from round14_depth_clip import capture
from round11_layer_probe import default_runtime,NAMES
from compute_fixed_mount_mask import RobotGeometry
from run_round8_regression import STUDY,save,digest


def world(root,out,near_board=False):
    rt=default_runtime(root);source=rt/'src/arm_description/worlds/maixsense_empty.world';scene=ET.parse(source);w=scene.find('.//world')
    robot=RobotGeometry(rt/'src/arm_description/urdf/Arm.urdf');head=robot.poses(['link4_sensor2_tof_link'],np.zeros(7))['link4_sensor2_tof_link'][0]
    center=head[:3,3]+.45*head[:3,2];rpy=Rotation.from_matrix(head[:3,:3]).as_euler('xyz')
    model=ET.SubElement(w,'model',name='round15_equivalence_board');ET.SubElement(model,'static').text='true';ET.SubElement(model,'pose').text=' '.join(map(str,np.r_[center,rpy]));link=ET.SubElement(model,'link',name='board')
    for kind in ('collision','visual'):
        part=ET.SubElement(link,kind,name='board');geom=ET.SubElement(part,'geometry');box=ET.SubElement(geom,'box');ET.SubElement(box,'size').text='.45 .45 .02'
    if near_board:
        H=robot.poses(['link4_sensor1_tof_link'],np.zeros(7))['link4_sensor1_tof_link'][0]
        model=ET.SubElement(w,'model',name='round15_near_equivalence_board');ET.SubElement(model,'static').text='true'
        ET.SubElement(model,'pose').text=' '.join(map(str,np.r_[H[:3,3]+.1*H[:3,2],Rotation.from_matrix(H[:3,:3]).as_euler('xyz')]))
        link=ET.SubElement(model,'link',name='near_board')
        for kind in ('collision','visual'):
            part=ET.SubElement(link,kind,name='near_board');geom=ET.SubElement(part,'geometry');box=ET.SubElement(geom,'box');ET.SubElement(box,'size').text='.06 .06 .02'
    out.mkdir(exist_ok=True,parents=True);target=out/'board.world';scene.write(target);save(out/'board.json',dict(world_sha256=digest(target),source_sha256=digest(source),center_m=center.tolist(),rpy_rad=rpy.tolist(),size_m=[.45,.45,.02]));return target


def compare(root):
    out=root/STUDY/'612_round15/g2';sets=[out]
    extra=out/'near_supplement'
    if (extra/'clip015/capture.json').exists() and (extra/'clip002/capture.json').exists():sets.append(extra)
    report=[]
    for h,name in enumerate(NAMES):
        count=good=near=far=nan=other=0;maximum=0.;pose_delta=0.
        for folder in sets:
            for a_path in (folder/'clip015').glob('pose*.npz'):
                b_path=folder/'clip002'/a_path.name
                if not b_path.exists():continue
                a=np.load(a_path);b=np.load(b_path);x,y=a['depth'][h],b['depth'][h]
                both=np.isfinite(x)&np.isfinite(y)&(x>=.15)&(y>=.15)&(x<.75)&(y<.75)
                delta=abs(x[both]-y[both]);count+=int(both.sum());good+=int((delta<=.001).sum());maximum=max(maximum,float(delta.max()) if len(delta) else 0.)
                close=np.isfinite(y)&(y<.15);near+=int(close.sum());far+=int((close&np.isfinite(x)&(x>=.15)).sum());nan+=int((close&~np.isfinite(x)).sum());other+=int((close&np.isfinite(x)&(x<.15)).sum())
                pose_delta=max(pose_delta,float(max(abs(a['q']-b['q']))))
        report.append(dict(sensor=name,both_range_pixels=count,within_1mm_fraction=good/count if count else None,maximum_depth_difference_mm=maximum*1000,
            near_surface_pixels=near,old_far_finite=far,old_no_return=nan,old_other=other,maximum_joint_pose_difference_rad=pose_delta,
            passed=bool(count>=1000 and good/count>=.999)))
    save(out/'comparison.json',dict(rows=report,passed=all(x['passed'] for x in report),sources=[str(p) for p in sets]));print(report,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--near',type=float,choices=[.15,.02]);p.add_argument('--near-board',action='store_true');a=p.parse_args();out=a.workspace/STUDY/'612_round15/g2'
    if a.near is None:compare(a.workspace)
    else:
        if a.near_board:out=out/'near_supplement'
        with (a.workspace/STUDY/'612_round11/gazebo_series.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);dest=out/('clip015' if a.near==.15 else 'clip002')
            if dest.exists() and not (dest/'capture.json').exists():
                number=1
                while dest.with_name(dest.name+'_startup'+str(number)).exists():number+=1
                dest.rename(dest.with_name(dest.name+'_startup'+str(number)))
            capture(a.workspace,dest,a.near,13541,world(a.workspace,out,near_board=a.near_board))
