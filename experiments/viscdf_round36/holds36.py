"""Attribute named holds against retained state, motion, and native receipt journals."""
from bisect import bisect_right
from collections import Counter
import json
import zipfile

import numpy as np

from common36 import OUT, R35, V8, read, save, sha
from h1_36 import events

PHYSICS=np.dtype([('ns','<i8'),('states','<f8',28),('contacts','<u4')])
TYPE={'state_evidence_retry_exhausted_hold':'S','replacement_generation_resource_exhausted_hold':'R',
      'handoff_residual_context_unavailable_hold':'H'}
REASONS={
    'S':'Native state-evidence retry budget exhausted for current observation epoch. Exact request ID needs a state-evidence transaction receipt.',
    'R':'Replacement proposal resource exhausted. The native reservation log is the source for specific wait requests.',
    'H':'A remaining handoff lacked the same certified residual context. Native state-machine hold, not a physical collision.',
}


def classify_motion(qd, state):
    if np.max(np.abs(qd))<=.01:
        return 'stationary'
    mode=state.get('state') if state else None
    if mode=='NORMAL':
        return 'goal_motion'
    if mode in ('REPAIR','PROBE'):
        return 'observation_or_repair_motion'
    return 'motion_unclassified'


def summarize(packet):
    with zipfile.ZipFile(packet) as archive:
        window=json.loads(archive.read('window/result.json'))
        arm=window['clock']['arm_clock_ns']
        end=window['clock']['cutoff_ros_ns']
        physical=np.frombuffer(archive.read('window/physics.bin'),PHYSICS)
        ts=physical['ns']
        regime=events(archive,'regime_summary')
        rt=[t for t,_ in regime]
        candidates=events(archive,'verification_outcome')
        verification=Counter((r.get('result'),r.get('safety_gate')) for t,r in candidates if arm<=t<=end)
        rows=[]
        for t,r in events(archive,'local_planner_summary'):
            name=r.get('event','')
            if not arm<=t<=end or not name.endswith('_hold'):
                continue
            k=bisect_right(rt,t)-1
            mode=regime[k][1] if k>=0 else {}
            pos=int(np.searchsorted(ts,t,'right'))-1
            motion=classify_motion(physical['states'][pos,7:14],mode) if pos>=0 else 'unknown'
            typ=TYPE.get(name,'other')
            prior=[dict(stamp_ns=stamp,seq=x.get('seq'),candidate_stamp=x.get('raw_candidate_stamp_ns'),
                        audited_stamp=x.get('audited_trajectory_stamp_ns'),gate=x.get('safety_gate'),
                        result=x.get('result'),protocol_reason=x.get('vbc_protocol_reason'))
                   for stamp,x in candidates if max(arm,t-500_000_000)<=stamp<=t]
            rows.append(dict(time_s=(t-arm)*1e-9,native_name=name,type=typ,motion=motion,
                             regime=mode.get('state'),observation_token=r.get('observation_token'),
                             plan_seq=r.get('plan_seq'),query_stamp_ns=r.get('query_stamp_ns'),
                             exact_requested_evidence_id=None, nearby_outcomes=prior,
                             reason=REASONS.get(typ,'Original native named hold, no additional inference.')))
    return dict(reached=window['reached'],holds=rows, verification=[dict(result=a,gate=b,count=n)
                for (a,b),n in verification.items()], packet_sha256=sha(packet))


def report():
    prior=read(V8.parent/'AVR_paired.json')['rows']
    rows=[]
    for row in prior:
        old=row['AVR']
        if old['reached'] or old['last_progress_s']>=2.55:
            continue
        tag=old['tag']
        packet=R35/'paper_windows/round35'/(tag+'.zip')
        data=summarize(packet)
        rows.append(dict(dict(layout=old['scene_idx'],repeat=old['repeat'],tag=tag,
                              last_progress_s=old['last_progress_s'],strict_2_5=old['last_progress_s']<=2.5,
                              terminal_hold=old['last_hold_type'],nearest_goal_cm=old['min_goal_distance_cm']),**data))
    save(OUT/'HOLD/round35_early.json',dict(rows=rows,strict=sum(r['strict_2_5'] for r in rows),
                                         rounded_2_5=len(rows)))
    print('HOLD historical',len(rows),flush=True)


if __name__=='__main__':
    report()
