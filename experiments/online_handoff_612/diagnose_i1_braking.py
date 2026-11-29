"""Describe physical braking and the original H2 phase-table misses on the enrolled trials."""
import argparse
import csv
import re
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np
import yaml

from brake_start_trials import EDGES,STUDY,read
from calibrate_tracking_envelope import save_json,sha
from round9_physical_sources import LINKS,Trial,W,groups


def write_csv(path,rows):
    with path.open('w',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def vectors(values):
    if not values:return {'count':0,'min':None,'median':None,'p90':None,'max':None}
    return dict(count=len(values),min=float(np.min(values)),median=float(np.median(values)),
                p90=float(np.percentile(values,90)),max=float(np.max(values)))


@lru_cache(maxsize=40)
def limits_from_session(session):
    log=session/'limiter.log';text=log.read_text(errors='replace');m=re.search(r'accel=\[([^\]]+)\]',text)
    if not m:raise ValueError('No live acceleration limit: '+str(session))
    limit=np.asarray([float(x) for x in m[1].split()]);controller=W/'src/arm_description/config/controllers_watchdog.yaml'
    expected=read(session/'provenance.json')['controller_config_sha256']
    if sha(controller)!=expected:raise ValueError('Physical watchdog config not the one fitted')
    high=np.array(yaml.safe_load(controller.read_text())['care_arm']['arm_group_velocity_controller']['acceleration_limits'])
    if limit.shape!=(7,) or high.shape!=(7,):raise ValueError('Missing joint acceleration limits')
    return limit,high,sha(log),expected


def physically_settled(t,v,tol=.001):
    above=np.flatnonzero(np.abs(v)>tol);i=int(above[-1]+1) if len(above) else 0
    if i>=len(t):return None,False
    return i,bool(t[-1]-t[i]>=50_000_000)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--workspace',type=Path,required=True);a=p.parse_args();root=a.workspace.resolve()
    study=root/STUDY;out=study/'612_round9/i1';h2=study/'612_round8/h2';g1=read(study/'612_round7/g1/v3_age50_brake_start.json')
    phase=read(h2/'phase_envelope.json');combined=read(h2/'independent_combined_radius.json')
    comp=defaultdict(list)
    with (h2/'independent_physical_exceedances.csv').open() as fp:
        for row in csv.DictReader(fp):comp[row['cohort'],int(row['index'])].append(row)
    comb={(r['cohort'],r['index']):r['confirmed_geometry_witnesses'] for r in combined['trials']}
    movements=[];rates=[];events=[];phase_bins=defaultdict(lambda:defaultdict(list));components=[];sessions={}
    for co in groups(root,False):
        for f in sorted((co/'trials').glob('*.json')):
            x=Trial(co,f);r=x.record;key=(co.name,r['index']);t=x.ns;trigger=int(t.searchsorted(x.native['trigger_ns']))
            onset=int(t.searchsorted(x.times['first_confirmed_actuator_braking_command_by_ns']));times=t[onset:];v=x.phy['v'][onset:];limit,watchdog,limsha,configsha=limits_from_session(x.session)
            sessions[str(x.session)]=dict(limiter_log_sha256=limsha,controller_config_sha256=configsha,live_limiter_joint_acceleration_rad_s2=limit.tolist(),watchdog_acceleration_rad_s2=watchdog.tolist())
            joint=[]
            for j in range(7):
                stamp_ok,confirmed=physically_settled(times,v[:,j]);acc=None;duration=None
                if stamp_ok is not None and stamp_ok>0 and abs(v[0,j])>.001:
                    duration=(times[stamp_ok]-times[0])*1e-9
                    acc=max(0.,float((abs(v[0,j])-abs(v[stamp_ok,j]))/duration))
                joint.append((acc,confirmed));rates.append(dict(cohort=co.name,index=r['index'],joint=g1['joint_names'][j],
                      actual_brake_command_by_ns=x.times['first_confirmed_actuator_braking_command_by_ns'],initial_abs_speed_rad_s=abs(v[0,j]),
                      time_to_last_moving_plus_one_s=duration,rest_dwell_50ms=confirmed,average_deceleration_rad_s2=acc,
                      live_limiter_rad_s2=limit[j],ratio_to_live_limiter=None if acc is None else acc/limit[j],
                      watchdog_rad_s2=watchdog[j],ratio_to_watchdog=None if acc is None else acc/watchdog[j]))
            for l in LINKS:
                lev=np.array(g1['links'][l]['lever_m']);av=float(np.abs(x.phy['v'][trigger])@lev);b=int(np.searchsorted(EDGES,av))
                row=dict(cohort=co.name,index=r['index'],link=l,bin=b,trigger_actual_mps=av,trigger_reference_mps=float(np.abs(x.sv[trigger])@lev),
                       trigger_ns=x.native['trigger_ns'],response_s=x.times['tau_s'],native_to_limiter_s=(x.times['first_limiter_braking_command_ns']-x.native['trigger_ns'])*1e-9,
                       actual_applied_by_ns=x.times['first_confirmed_actuator_braking_command_by_ns'])
                # Ordinate is the original same-link lever speed. Also give each
                # contributing joint's own dimensionless ratio separately below.
                live=np.flatnonzero(lev>0);settled,confirmed=physically_settled(times,np.max(np.abs(v[:,live]),axis=1));la=None
                if settled is not None and settled>0 and confirmed:
                    la=float((np.abs(v[0])@lev-np.abs(v[settled])@lev)/((times[settled]-times[0])*1e-9))
                row['measured_link_bound_deceleration_m_s2']=la
                affected=[j for j in live if joint[j][1] and joint[j][0] is not None]
                row['contributing_joint_average_decel_rad_s2']=[float(joint[j][0]) for j in affected]
                row['ratios_to_limiter']=[float(joint[j][0]/limit[j]) for j in affected];row['ratios_to_watchdog']=[float(joint[j][0]/watchdog[j]) for j in affected]
                movements.append(row)
            for v0 in comb.get(key,[]):
                l=v0['link'];lev=g1['links'][l]['lever_m'];i=int(t.searchsorted(v0['ref_stamp_ns']));w_ns=v0['witnessed_ode_stamp_ns']
                av=float(np.abs(x.phy['v'][i])@lev);sv=float(np.abs(x.sv[i])@lev);iv=float(np.abs(x.prior[i,8:15])@lev)
                entry=dict(cohort=co.name,index=r['index'],phase=v0['phase'],link=l,bin=v0['bin'],source=v0['role'],source_ns=int(t[i]),
                          owner=r['execution_stamp_ns'],physical_witness_ns=w_ns,intervention_ns=x.native['trigger_ns'],
                          native_early=x.native['preempted_before_injection'],actual_source_mps=av,signed_source_mps=sv,issued_left_source_mps=iv,
                          actual_trigger_mps=float(np.abs(x.phy['v'][trigger])@lev),signed_trigger_mps=float(np.abs(x.sv[trigger])@lev),
                          frozen_e_m=v0['frozen_e_m'],source_tracking_upper_m=v0['source_tracking_upper_m'],
                          frozen_s_m=v0['frozen_s_m'],source_stop_upper_m=v0['source_to_physical_witness_upper_m'],
                          frozen_radius_m=v0['frozen_r_m'],movement_allowance_m=v0['allowable_material_excursion_m'],
                          material_lower_m=v0['material_lower_witness_m'],excess_m=v0['lower_excess_m'])
                events.append(entry);phase_bins[v0['phase'],l,v0['bin']]['combined'].append((key,entry['excess_m']))
            for c in comp.get(key,[]):
                if c['metric'] not in ('e','s','tau'):continue
                j=int(np.searchsorted(t,int(c['native_stamp_ns'])));l=c['link'];lev=g1['links'][l]['lever_m']
                if j>=len(t):raise ValueError('Component stamp outside native owner')
                components.append(dict(c,actual_source_mps=float(np.abs(x.phy['v'][j])@lev),signed_source_mps=float(np.abs(x.sv[j])@lev),
                                        issued_at_source_mps=float(np.abs(x.issued[j,8:15])@lev)))
                phase_bins[c['phase'],l,int(c['bin'])][c['metric']].append((key,float(c['excess'])))
    summary=[]
    for link in LINKS:
        for b,edge in enumerate(EDGES):
            sel=[r for r in movements if r['link']==link and r['bin']==b];collect=lambda k:[r[k] for r in sel if r[k] is not None]
            r=dict(link=link,bin=b,bin_upper_mps=float(edge),calibrated_cap_mps=g1['links'][link]['max_calibrated_speed_mps'],trial_count=len(sel))
            for name,vals in [('tau_s',collect('response_s')),('physical_deceleration_m_s2',collect('measured_link_bound_deceleration_m_s2')),
                              ('physical_joint_deceleration_rad_s2',[v for x in sel for v in x['contributing_joint_average_decel_rad_s2']]),
                              ('joint_ratio_to_live_limiter',[v for x in sel for v in x['ratios_to_limiter']]),('joint_ratio_to_watchdog',[v for x in sel for v in x['ratios_to_watchdog']])]:
                r.update({name+'_'+k:v for k,v in vectors(vals).items()})
            summary.append(r)
    bins=[];total=[]
    for (phase_name,l,b),ds in sorted(phase_bins.items()):
        row=dict(phase=phase_name,link=l,bin=b)
        for name in ('e','s','combined','tau'):
            entries=ds[name];row[name+'_trials']=len({k for k,v in entries});row[name+'_worst_excess']=max((v for k,v in entries),default=0.)
        bins.append(row)
    for phase_name in ('hold','start','cruise','decel','brake'):
        row=dict(phase=phase_name)
        for k in ('e','s','combined','tau'):
            vals=[item for (p,l,b),ds in phase_bins.items() if p==phase_name for item in ds[k]]
            row[k+'_trials']=len({a for a,v in vals});row[k+'_worst_excess']=max((v for a,v in vals),default=0.)
        total.append(row)
    max_rows=[max([v for v in events if v['index']==index and v['cohort']==co],key=lambda x:x['excess_m']) for co,index in sorted({(v['cohort'],v['index']) for v in events})]
    write_csv(out/'h2_phase_components.csv',total);write_csv(out/'h2_phase_link_bins.csv',bins);write_csv(out/'h2_nine_excursions.csv',max_rows)
    write_csv(out/'h2_material_witnesses.csv',events);write_csv(out/'h2_component_witnesses.csv',components)
    write_csv(out/'braking_by_speed.csv',summary);write_csv(out/'braking_joint_trials.csv',rates);save_json(out/'braking_sources.json',dict(sessions=sessions,trials=movements,
           method='τ from actual requested native STOP to first received plugin confirmation of decreasing-or-zero limiter output. Deceleration uses physical ODE speed at that confirmation and first joint-specific stable sample followed by at least 50 ms below 0.001 rad/s. Right-censored or already stationary responses excluded from rate ratios. Sources remain per joint and trial.'))
    print(total,flush=True)


if __name__=='__main__':main()
