"""Non-vacuous endpoint/interval, bin-upper and appended-tail checks."""
import json
import numpy as np
from common import OUT,F0_SOURCE,sha,save
from b3_probe import Probe
from s2_validate import POINTS
from b3_design import RobotGeometry,joint_limits,MODEL


def knots(q,t,v=None):
    q=np.atleast_2d(q);a=np.zeros((len(q),22));a[:,:7]=q;a[:,-1]=np.array(t)*1e9
    if v is not None:a[:,7:14]=v
    return a


def run():
    p=Probe();design=json.loads((OUT/'B3/validation2/design.json').read_text())['rows']
    limits=joint_limits(RobotGeometry(F0_SOURCE/MODEL));witness=None
    for row in design:
        mid=np.array(row['q_initial']);a=mid.copy();b=mid.copy();a[0]-=.9;b[0]+=.9
        if np.any(a<limits[:,0]) or np.any(b>limits[:,1]):continue
        dq=(b-a)/60.;required=p.values(dq)[:,2]
        dmid=p.distances(mid,POINTS)[0];ids=np.flatnonzero((dmid[:,6]>=0.)&(dmid[:,6]<.005))
        if not len(ids):continue
        endpoints=p.distances(np.stack((a,b)),POINTS[ids]);good=np.flatnonzero(np.all(endpoints>=required,axis=(0,2)))
        if not len(good):continue
        cell=int(ids[good[0]]);trajectory=knots(np.stack((a,b)),[0.,60.],np.stack((dq,dq)))
        free=p.audit(trajectory,[]);cross=p.audit(trajectory,[cell])
        if not free['safe'] or cross['safe'] or not cross['has_blocker']:raise RuntimeError('Whole-interval audit missed an interior crossing')
        tail=knots(np.stack((a,a,mid,mid)),[0.,.1,60.1,60.2])
        tail_result=p.audit(tail,[cell])
        if tail_result['safe'] or tail_result['blocker_interval']<1:raise RuntimeError('Appended brake/hold tail omitted')
        # A trapezoid-integrated acceleration interval must select the upper
        # endpoint derivative bin even at its low-speed beginning.
        v0=np.zeros(7);v1=np.zeros(7);v0[0]=.01;v1[0]=.3
        target=a+.5*(v0+v1)*.1
        speed_case=p.audit(knots(np.stack((a,target)),[0.,.1],np.stack((v0,v1))),[cell])
        # Choose an on-body cell if the endpoint-crossing witness is far from
        # this separate short interval, so the bin assertion is non-vacuous.
        if not speed_case['has_blocker']:
            near=p.distances(a,POINTS)[0];other=int(np.argmin(near.min(axis=1)))
            speed_case=p.audit(knots(np.stack((a,target)),[0.,.1],np.stack((v0,v1))),[other])
        if not speed_case['has_blocker']:raise RuntimeError('No speed-bin witness')
        link=p.links.index(speed_case['blocker_link']);expected=p.values(v1)[link,2]
        if abs(speed_case['required_m']-expected)>1e-10:raise RuntimeError('Interval selected a nodal/lower speed bin')
        witness=dict(design_index=row['index'],q_mid=mid.tolist(),q_endpoints=[a.tolist(),b.tolist()],cell=cell,point_m=POINTS[cell].tolist(),
            endpoint_clearances_m=endpoints[:,good[0],:].tolist(),interval_required_m=required.tolist(),
            all_endpoints_pass=True,free_map=free,interior_crossing=cross,appended_brake_hold_tail=tail_result,
            interval_speed_bin=speed_case,expected_interval_required_m=float(expected));break
    if witness is None:raise RuntimeError('Could not enroll a true endpoint-safe/interior-unsafe witness')
    save(OUT/'S1/assessment.json',dict(passed=True,probe_sha256=p.sha,table_sha256=sha(OUT/'B3/brake_table_B3.json'),witness=witness,
        scope='Exact primitive material surfaces, all moving links, real50mm UNKNOWN center; original interval endpoints pass while its interior fails; appended tail and upper speed bin checked'))
    print('S1 interval, tail and speed-bin checks passed',flush=True)


if __name__=='__main__':run()
