"""Production predictor versus real ODE stops and exact-center injections."""
import json
import numpy as np
from common import OUT,STUDY,sha,save
from b3_probe import Probe
from b3_measure import configure,Trial,features
from b3_table import check,read_features

SHAPE=(38,38,23)
POINTS=np.array(np.unravel_index(np.arange(np.prod(SHAPE)),SHAPE)).T*.05+[-.95,-.95,0.]


def run():
    configure(False);probe=Probe();table=probe.table
    mask=json.loads((STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json').read_text())
    masked={int(np.ravel_multi_index(v['index'],SHAPE)) for v in mask['voxels']}
    rows=[];universal=[]
    # A same-material displacement upper proves d(source)-s <= d(actual)
    # simultaneously for EVERY center. No map or injection fits this bound.
    for cohort in ('validation1','validation2','near_zero','near_zero2'):
        for feature in read_features(cohort):
            errors=check(table,feature)
            universal.append(dict(cohort=cohort,index=feature['index'],covered=not errors,errors=errors))
        folder=OUT/'B3'/cohort
        for file in sorted((folder/'trials').glob('*.json')):
            recordfile=OUT/'S2/trials'/(cohort+'_'+file.name)
            if recordfile.exists():
                old=json.loads(recordfile.read_text())
                if old['probe_sha256']!=probe.sha:raise RuntimeError('S2 probe changed; retain old assessment separately')
                rows.append(old);continue
            x=Trial(folder,file);start=int(np.searchsorted(x.ns,x.native['trigger_ns']))
            physical=np.stack((x.phy['q'][start:],x.phy['post_q'][start:]),axis=1).reshape(-1,7)
            tail,_=features.stop_evidence(x)
            if len(tail):physical=np.vstack((physical,np.stack((tail['q'],tail['post_q']),axis=1).reshape(-1,7)))
            # Candidate UNKNOWN centers lie just OUTSIDE the final physical
            # body. The complete real1ms path decides the dangerous distance.
            final=probe.distances(physical[-1],POINTS)[0].min(axis=1)
            ids=np.flatnonzero((final>=0.)&(final<.005))
            ids=np.array([int(i) for i in ids if int(i) not in masked],np.int32)
            if not len(ids):raise RuntimeError('No on-grid danger center for '+str(file))
            ds=probe.distances(physical,POINTS[ids]);minimum=ds.min(axis=(0,2))
            # Prefer a strictly exterior sweep witness where available.
            outside=np.flatnonzero(minimum>=0.)
            j=int(outside[np.argmin(minimum[outside])]) if len(outside) else int(np.argmax(minimum))
            cell=int(ids[j]);actual_signed=float(minimum[j]);actual=max(0.,actual_signed)
            predicted=probe.predict(x.phy['q'][start],x.phy['v'][start],[cell])
            row=dict(cohort=cohort,index=int(file.stem),cell=cell,point_m=POINTS[cell].tolist(),
                q=x.phy['q'][start].tolist(),dq=x.phy['v'][start].tolist(),
                actual_signed_minimum_m=actual_signed,actual_center_to_body_distance_m=actual,
                predicted_lower_m=predicted,prediction_le_actual=bool(predicted<=actual_signed+1e-10),
                danger_in_0_h=bool(0<=actual<.005),triggered=bool(predicted<.005),
                physical_states=len(physical),raw_trial_sha256=sha(file),probe_sha256=probe.sha)
            save(recordfile,row);rows.append(row)
            if len(rows)%25==0:print('S2 recorded stops',len(rows),'/',728,flush=True)
    save(OUT/'S2/real_stops.json',dict(passed=all(r['prediction_le_actual'] and r['triggered'] and r['danger_in_0_h'] for r in rows)
         and all(r['covered'] for r in universal),trials=len(rows),
         all_center_same_material_certificates=universal,point_injections=rows,table_sha256=sha(OUT/'B3/brake_table_B3.json'),probe_sha256=probe.sha))
    boundary(probe,masked)


def boundary(probe,masked):
    from b3_design import RobotGeometry,joint_limits,MODEL
    from common import F0_SOURCE
    limits=joint_limits(RobotGeometry(F0_SOURCE/MODEL))
    designs=json.loads((OUT/'B3/validation2/design.json').read_text())['rows']
    rng=np.random.default_rng(6225201)
    rows=[];pose=0
    while len(rows)<1000:
        q=np.array(designs[pose%len(designs)]['q_initial'],float)
        dq=rng.normal(size=7);dq*=rng.uniform(.001,.5)/max(abs(dq));values=probe.values(dq)
        distances=probe.distances(q,POINTS)[0];ratios=distances/values[:,2]
        critical=np.min(ratios,axis=1);ids=np.flatnonzero((critical>=1.005)&(critical<=1.045))
        rng.shuffle(ids)
        for cell in ids[:8]:
            if int(cell) in masked:continue
            dt=.001;nominal=q+np.arange(5)[:,None]/4*dt*dq
            nominal_d=probe.distances(nominal,POINTS[cell])[:,0,:]
            if np.min(nominal_d/values[:,2])<1. or np.min(nominal_d/values[:,2])>1.05:continue
            # Nearest of five samples is at most dt/8 away. The full-joint
            # material speed bound certifies ALL intermediate configurations.
            continuous_lower=nominal_d.min(axis=0)-(probe.levers@abs(dq))*dt/8.
            if np.any(continuous_lower<values[:,2]):continue
            # Deliberate tracking offset toward the critical body. Bound every
            # material point's offset by the full-box lever, at98% of e.
            link=int(np.argmin(ratios[cell]));eps=1e-5
            if np.max(nominal_d[:,link]/values[link,2])>1.05:continue
            perturb=q+np.eye(7)*eps
            grad=(probe.distances(perturb,POINTS[cell])[:,0,link]-distances[cell,link])/eps
            norm=float(np.linalg.norm(grad));direction=-grad/norm if norm>1e-9 else np.ones(7)/np.sqrt(7)
            bound=probe.levers@abs(direction);scale=.98*float(np.min(values[bound>0,0]/bound[bound>0]))
            offset=scale*direction;actual=nominal+offset
            if np.any(actual<limits[:,0]) or np.any(actual>limits[:,1]):continue
            predictions=[probe.predict(a,dq,[int(cell)]) for a in actual]
            errors=probe.levers@abs(offset)
            rows.append(dict(index=len(rows),design_pose=pose%len(designs),cell=int(cell),
                nominal_q=nominal.tolist(),measured_q=actual.tolist(),dq=dq.tolist(),
                critical_link=probe.links[link],critical_ratio_min=float(np.min(nominal_d/values[:,2])),
                critical_ratio_max=float(np.max(nominal_d[:,link]/values[link,2])),
                tracking_material_upper_m=errors.tolist(),e_m=values[:,0].tolist(),
                continuous_nominal_lower_m=continuous_lower.tolist(),r_m=values[:,2].tolist(),
                errors_within_e=bool(np.all(errors<=values[:,0]+1e-12)),
                predicted_lower_m=predictions,false_stop=bool(min(predictions)<.005-1e-12)))
            if len(rows)>=1000:break
        pose+=1
        if pose>5000:raise RuntimeError('Boundary cohort enrollment exhausted')
        if pose%25==0:print('S2 boundary segments',len(rows),'/1000',flush=True)
    bad=sum(r['false_stop'] for r in rows)
    save(OUT/'S2/boundary.json',dict(passed=bad<=10 and all(r['errors_within_e'] for r in rows),segments=len(rows),
        false_stops=bad,false_stop_fraction=bad/len(rows),rows=rows,probe_sha256=probe.sha,
        scope='Exact50mm grid center, all moving-link clearances>=r, critical link1.00–1.05r;5-sample1ms segments with adversarial bounded tracking offset'))
    print('S2 boundary false stops',bad,'/1000',flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--boundary-only',action='store_true');a=p.parse_args()
    if a.boundary_only:
        mask=json.loads((STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json').read_text())
        boundary(Probe(),{int(np.ravel_multi_index(v['index'],SHAPE)) for v in mask['voxels']})
    else:run()
