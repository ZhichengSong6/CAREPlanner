"""Read-only verification of the user-defined Round 15 P2 stop condition."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import numpy as np
from audit_mount_envelope import flange_gaps, replay
from compute_fixed_mount_mask import RobotGeometry, distance, FLANGE_CENTERS
from run_round8_regression import STUDY, load, save

CELLS=(16147,16170,16193,17021,17044,17067,17895,17918,17941)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def solids(model,q):
    moving=sorted(set(model.geometry_by_link)-model.fixed_links)
    poses=model.poses(moving,q);result=[]
    for link in moving:
        for p in model.geometry_by_link[link]:
            transform=poses[link][0]@p['origin'];g=p['geometry']
            result.append(dict(link=link,name=p['name'],type=p['type'],center=transform[:3,3].tolist(),
                rotation=transform[:3,:3].reshape(-1).tolist(),
                half_size=(np.asarray(g.size)/2).tolist() if p['type']=='box' else [0.,0.,0.],
                radius=g.radius if p['type']!='box' else 0.,half_length=g.length/2 if p['type']=='cylinder' else 0.))
    return result


def probe(root):
    if os.environ.get('CARE_ROUND15_P2_DIAGNOSTICS')!='true':
        raise RuntimeError('Read-only probe requires CARE_ROUND15_P2_DIAGNOSTICS=true; default is off')
    checkout=Path(__file__).resolve().parents[2];out=root/STUDY/'612_round15/p2';out.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).with_name('round15_p2_native.cpp');binary=out/'native_probe'
    runtime=root/'outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime'
    recipe=runtime/'build/care_confidence_map/CMakeFiles/trajectory_vbc_selector_temporal_cluster_node.dir/flags.make'
    variables=dict(line.split(' = ',1) for line in recipe.read_text().splitlines() if ' = ' in line)
    flags=[]
    for key in ('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS'):
        flags+=shlex.split(variables[key].replace('r1_unknown_task_continuation_','r1_unknown_task_lookahead_'))
    subprocess.run(['/usr/bin/c++','-I'+str(checkout/'src/care_confidence_map/include'),*flags,'-O1',str(source),'-o',str(binary),'-lcrypto'],check=True)
    calibration=load(root/STUDY/'612_round10/j1/i3a/deployment.json')['approved_unified_file']
    expected=np.load(root/STUDY/'612_round14/p1/c623xf1014e1retry2/native_priors.npz')
    reports=[]
    for tag,key in [('c624m1014e1retry1','large'),('c624hempty014e1','small')]:
        urdf=root/'.runtime_tmp'/tag/'baseline/fixed/runtime/src/arm_description/urdf/Arm_with_self_filter_collision.urdf'
        model=RobotGeometry(urdf)
        evidence=load(root/STUDY/'612_round14/evidence'/tag/'summary.json')
        if not evidence['exact_registered_prior_matches']:
            raise ValueError('Recorded initial native grid does not match the registered prior')
        measured=np.load(root/STUDY/'612_round14'/('c' if key=='large' else 'h')/'metrics'/tag/(tag+'_physical.npz'))
        q=measured['q'][0];body=solids(model,q);input_file=out/(tag+'_input.json')
        save(input_file,dict(urdf=str(urdf),envelope=calibration,solids=body,cells=CELLS))
        native=json.loads(subprocess.check_output([str(binary),str(input_file)],text=True))
        poses=model.poses(list(model.geometry_by_link),q);rows=[]
        for row in native:
            idx=row['cell'];point=replay.COORDS[idx];all_solids=[]
            for link,primitives in model.geometry_by_link.items():
                for part in primitives:
                    transform=poses[link][0]@part['origin'];local=(point-transform[:3,3])@transform[:3,:3]
                    d=float(distance(part,local))
                    if d<.006651248688107458:all_solids.append(dict(link=link,collision=part['name'],fixed=link in model.fixed_links,distance_m=d))
            independent=min(r['distance_m'] for r in all_solids if not r['fixed'])
            rows.append(dict(row,center_m=point.tolist(),python_distance_m=independent,
                native_python_error_m=abs(independent-row['moving_distance_m']),
                starting_prior_free=bool(expected[key][idx]),under_r0_solids=all_solids))
        _,gaps=flange_gaps(model,q)
        reports.append(dict(tag=tag,measured_stamp_ns=int(measured['t_ns'][0]),q=q.tolist(),
            urdf_sha256=sha(urdf),fixed_links=sorted(model.fixed_links),rows=rows,
            recorded_initial_native_grid_matches_registered_prior=True,
            initial_map_receipt_sha256=sha(root/STUDY/'612_round14/evidence'/tag/'summary.json'),
            s6_centers_m=FLANGE_CENTERS.tolist(),s6_envelope_box_gaps_m=gaps.tolist()))
    stop=all(r['link']=='link1' and r['moving_distance_m']<.005 and r['native_python_error_m']<=1e-6
        and r['free_pass'] and not r['unknown_pass'] for w in reports for r in w['rows'])
    record=dict(flag='CARE_ROUND15_P2_DIAGNOSTICS=true',scope='No planner, sensor, map or controller is started or changed',
        source_sha256=sha(source),native_binary_sha256=sha(binary),envelope=calibration,
        production_function='VbcPrimitive::signedDistance and unifiedFrame; world transforms from recorded URDF FK',
        isolation='Each FREE/UNKNOWN pair differs in one cell; all other in-grid cells are FREE to isolate that witness',
        active_header_sha256=sha(checkout/'src/care_confidence_map/include/care_confidence_map/primitive_geometry.hpp'),
        stop_condition_met=stop,windows=reports,
        full_1000_pose_parity_test='not run: explicit stop condition already met; this is an isolated native witness test, not full recorded-map parity',
        decision='Stop and report; no mask, prior, body ownership or safety changes')
    save(out/'stop_condition.json',record)
    if not stop:raise RuntimeError('Witness did not satisfy every stop-condition check; inspect result before deciding')
    print(json.dumps(dict(stop_condition_met=stop,windows=len(reports),native_witnesses=sum(len(w['rows']) for w in reports),
        maximum_distance_error_m=max(r['native_python_error_m'] for w in reports for r in w['rows']))),flush=True)
    return record


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);probe(p.parse_args().workspace)
