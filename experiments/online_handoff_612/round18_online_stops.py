"""Compare existing actual online stop records against the unchanged source-age table."""
import argparse
from collections import Counter
from pathlib import Path
import numpy as np
from round18_protocol import stage,enabled
from round18_s0 import current_table,interval_status
from run_round8_regression import STUDY,load,save,digest
from brake_start_envelope import geometry
from brake_start_trials import MODEL
from round18_protocol import W
from calibrate_tracking_envelope import displacements

def run(root):
    enabled('CARE_ROUND18_S0');tablefile,table=current_table(root);g,solids=geometry(W/MODEL)
    windows=[]
    for number in (16,17):
      for file in sorted((root/STUDY/('612_round'+str(number))).glob('*/metrics/*/metrics.json')):
        m=load(file);tag=m['tag'];physical=file.parent/(tag+'_physical.npz')
        if not physical.exists():physical=root/STUDY/('612_round'+str(number))/'floor'/tag/(tag+'_physical.npz')
        events=(m.get('S5_native_stop_replay') or {}).get('events',[])
        entry=dict(round=number,tag=tag,events=[],physical_present=physical.exists(),metric_sha256=digest(file))
        if not events:entry['logged_stops']=m.get('M6_tracking_stop_count',0);windows.append(entry);continue
        if not physical.exists():entry['unresolved']='original physical series unavailable';entry['logged_stops']=len(events);windows.append(entry);continue
        with np.load(physical) as z:t,q=z['t_ns'],z['q']
        for event in events:
          n=event['native'];stop=dict(decision_ns=n.get('decision_ros_ns',n.get('stamp_ns')),owner=n['execution_stamp_ns'],reason=n['reason'],end_reason=event.get('end_reason'),links=[])
          if len(n.get('used_q',[]))!=7 or len(n.get('used_dq',[]))!=7:
            stop['unresolved']='native source q/dq unavailable';entry['events'].append(stop);continue
          source=n['joint_stamp_ns'];end=event['end_ns'];use=(t>=source)&(t<=end)
          if not use.any():stop['unresolved']='source-to-stop measured sequence unavailable';entry['events'].append(stop);continue
          actual=g.poses(list(table['links']),q[use]);origin=g.poses(list(table['links']),np.array(n['used_q']))
          for link,tab in table['links'].items():
            speed=float(abs(np.array(n['used_dq']))@np.array(tab['lever_m']));b=int(np.searchsorted(table['speed_upper_mps'],speed,side='left'))
            low,high=displacements(np.broadcast_to(origin[link],actual[link].shape),actual[link],solids[link])
            supported=speed<=tab['max_calibrated_speed_mps'] and b<len(tab['s_m'])
            limit=tab['s_m'][b] if supported else None
            status=interval_status(float(low.max()),float(high.max()),limit) if supported else 'outside_domain'
            stop['links'].append(dict(link=link,speed_mps=speed,bin=b,s_m=limit,actual_lower_m=float(low.max()),actual_upper_m=float(high.max()),status=status))
          stop['source_ns']=source;stop['source_age_ms']=(stop['decision_ns']-source)/1e6
          stop['complete_settled']=event.get('end_reason')=='settled';entry['events'].append(stop)
        entry['logged_stops']=len(events);windows.append(entry);print(tag,'stops',len(events),flush=True)
    old=load(root/STUDY/'612_round16/sv/summary.json')
    # The89 source-header sweeps are preserved numerical originals. They are
    # sampled JointState evidence, not a newly recovered1ms physics trace.
    historical=dict(stops=old['stops'],table_sha256=old['table_sha256'],
        overrun_components=[dict(tag=r['tag'],source_ns=r['joint_source_ns'],**v) for r in old['records'] for v in r['per_link'] if v['stop_displacement_lower_m']>v['s_m']+1e-10],
        ratios=old['ratios'],scope='Previously derived89 online source-header material sweeps; retained source SHA and limits, no invented dense original.')
    counts=Counter(v['status'] for w in windows for e in w['events'] for v in e.get('links',[]))
    result=dict(windows=windows,component_counts=dict(counts),historical89=historical,
       current_table_sha256=digest(tablefile),table_unchanged=True,
       scope='Physical(a): actual latched JointState pose through its own recorded stop interval. Replaced/right-censored intervals are explicitly incomplete, never certified as a settled stop. Raw intersample physics absent for old tasks.')
    save(stage(root)/'s0/online_stops.json',result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);a=p.parse_args();run(a.workspace)
