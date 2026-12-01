"""Reconstruct the six remaining safety-speed conflicts without relaxing them."""
import argparse,re
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from round13_qp_conflicts import conflicts
from round15_map_history import history
from score_hard_floor import nearest_unknown
from compute_fixed_mount_mask import RobotGeometry
from unified_margin import UnifiedMargin,JOINTS,LINKS
from slow_motion_attribution import rows
from run_round8_regression import STUDY,load,save


def analyze(root):
    before=root/STUDY/'612_round14';out=root/STUDY/'612_round15/e4';reports=[]
    calibration=Path(load(root/STUDY/'612_round10/j1/i3a/deployment.json')['approved_unified_file'])
    for row in load(before/'e3_replay.json'):
        if row['on_feasible']:continue
        target=out/(row['sample']+'.json')
        if target.exists():reports.append(load(target));continue
        p=load(before/(row['sample']+'_on.json'));iis=conflicts(p);stamp=int(p['query_stamp_ns']);rt=root/'.runtime_tmp'/row['tag']/'baseline/fixed/runtime';archive=next(rt.glob('*live_'+row['tag']+'.zip'))
        geom=RobotGeometry(rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf');table=UnifiedMargin.load(calibration,rt/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf',JOINTS)
        q=np.asarray(row['brake']['q0']);v=np.asarray(row['brake']['previous_command']);maps=history(root,row['tag']);j=np.searchsorted(maps['stamps'],stamp,side='right')-1
        if j<0:raise ValueError('No preserved pre-query native map')
        ds,_=nearest_unknown(geom,list(LINKS),q[None],maps['states'][j:j+1],np.zeros(1,int))
        measured=None;logs=[]
        with ZipFile(archive) as z:
            for r in rows(z,'joint_states'):
                at=int(r['field.header.stamp'])
                if at<=stamp and (measured is None or at>measured['stamp_ns']):
                    measured=dict(stamp_ns=at,q=[float(r['field.position'+str(k)]) for k in range(7)],dq=[float(r['field.velocity'+str(k)]) for k in range(7)])
            for line in z.read('logs/controlled.log').decode(errors='replace').splitlines():
                if '[SOLVER_MARGIN]' in line and ('query_ns='+str(stamp)+' ') in line:logs.append(line)
        links=[]
        for k,link in enumerate(LINKS):
            reserve=table.at(link,v)
            actual=table.at(link,np.asarray(measured['dq'])) if measured else None
            speed=float(np.asarray(table.rows[link][0])@abs(v))
            links.append(dict(link=link,planning_start_distance_m=float(ds[0,k]),command_r_m=reserve.r_m,command_material_speed_mps=speed,
                inside_command_r=bool(ds[0,k]<reserve.r_m),measured_r_m=actual.r_m if actual else None))
        record=dict(sample=row['sample'],tag=row['tag'],query_stamp_ns=stamp,planning_start_q=q.tolist(),previous_command_rad_s=v.tolist(),measured_start=measured,
            exact_map_stamp_ns=int(maps['stamps'][j]),exact_map_sequence=int(maps['seqs'][j]),iis=iis,links=links,native_solver_margin_records=logs,
            auxiliary_lower_source='appendSolverMarginBounds: z[0,j]>=abs(previous command[j]); later z>=0; |u_k| and |u_(k-1)| <= z_k.',
            auxiliary_upper_source='Lever-weighted sum(z_k)<=cap(link,k), inverted from minimum clearance at both q_bar endpoints, with half-step travel and QP absolute-error reserve.',
            scope='IIS is deletion-minimal scalar subsystem; original matrix does not retain every q_bar pose or link-row label. Start q and measured q are reported separately, never substituted.')
        save(target,record);reports.append(record);print(row['sample'],len(iis['conflicts']),min(x['planning_start_distance_m'] for x in links),flush=True)
    save(out/'summary.json',dict(samples=reports,online_change=False,design=[
        'Keep h and the full final/execute audits unchanged.',
        'Prove per-node kinematic infeasibility against the measured-start maximum-deceleration trajectory B.',
        'Only at proved unavoidable nodes, permit speed-support z up to B, while bounding each physical joint speed by B and retaining its sign/deceleration dynamics.',
        'Recompute r from the resulting physical velocity support; never certify using the old, smaller speed cap.',
        'If clearance cannot support that r, no nominal candidate is signable: retain controlled braking and report a named safety state.',
        'Resume ordinary caps only after measured state enters their feasible set. This is a design, not an online implementation.']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);analyze(p.parse_args().workspace)
