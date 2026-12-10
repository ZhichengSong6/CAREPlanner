"""Exact simulated-time partition of retained EtP adapter journals/physics."""
import collections
from core_evidence30 import *
TAGS=['c639eg04019e1','c639eg06023e1','c639eg16004e1','c639eg17029e1','c639eg19026e1','c639eg20015e1','c639eg25021e1','c639eg26028e1','c639eg36019e1','c639eg39026e1']
def run():
    out=OUT/'P1/D5';p=out/'registration.json'
    if not p.exists():save(p,dict(wall_ns=time.time_ns(),source_sha256=sha(__file__),tags=TAGS,time_domain='simulation nanoseconds;1ms physics intervals',priority=['decision pending','moving under last accepted exploration','moving under last accepted native-goal','holding/blocked'],moving_threshold_max_joint_rad_s=.01,decision_start_end='Exact decision_started to decision_completed, natural unfinished decision right-censored at window end.',role='Last accepted exploration_signoff_completed/goal_signoff_completed, not the latest failed request. Outside decision periods, moving without an accepted role is separately unresolved.',overlap_note='Decision-pending time may overlap physical motion. It measures an outstanding decision, not proof of idle time. Motion-overlap is reported separately. Subtraction is a diagnostic optimistic time bound, not an attained result.'))
    rows=[]
    for tag in TAGS:
        c=Core(tag);r=c.json('window/result.json');lo=r['clock']['arm_clock_ns'];hi=lo+60_000_000_000;events=c.jsonl('window/viscdf_audit/etp_progress.jsonl');groups=collections.defaultdict(list)
        for e in events:groups[e.get('sequence')].append(e)
        phy=np.frombuffer(c.read('window/physics.bin'),dtype=[('ns','<i8'),('states','<f8',28),('contacts','<u4')]);phy=phy[(phy['ns']>=lo)&(phy['ns']<=hi)];t=phy['ns'][:-1];dt=np.diff(phy['ns'])*1e-9
        if len(t)!=60000 or abs(dt.sum()-60)>1e-7:raise RuntimeError('Physical window incomplete')
        pending=np.zeros(len(t),bool);intervals=[];changes=[];goal_accept=0;explore_accept=0
        for seq,ee in groups.items():
            starts=[e for e in ee if e['kind']=='decision_started'and lo<=e['ros_ns']<hi]
            if starts:
                begin=starts[0]['ros_ns'];ends=[e['ros_ns']for e in ee if e['kind']=='decision_completed'and e['ros_ns']>=begin];end=min(ends)if ends else hi;end=min(hi,end)
                pending|=(t>=begin)&(t<end);intervals.append(dict(sequence=seq,start_ns=begin,end_ns=end,right_censored=not ends))
            for e in ee:
                if e['kind']in('exploration_signoff_completed','goal_signoff_completed')and e.get('receipt',{}).get('accepted')is True:
                    role=1 if e['kind'].startswith('exploration')else 2;changes.append((e['ros_ns'],role));goal_accept+=role==2;explore_accept+=role==1
        role=np.zeros(len(t),np.int8)
        for stamp,value in sorted(changes):role[t>=stamp]=value
        moving=np.max(abs(phy['states'][:-1,7:14]),axis=1)>.01
        labels=np.full(len(t),3,np.int8);labels[moving&(role==1)]=1;labels[moving&(role==2)]=2;labels[moving&(role==0)]=4;labels[pending]=0
        seconds=[float(dt[labels==k].sum())for k in range(5)]
        if abs(sum(seconds)-60)>1e-7:raise RuntimeError('Partition is not exhaustive/disjoint')
        held=c.messages('native/local_planner_summary.csv',lo,hi);holds=[dict(sim_s=(ts-lo)*1e-9,fields=f)for ts,f,_ in held if'hold'in f.get('event','')];last=holds[-1]if holds else None
        accepted_roles=[v for _,v in sorted(changes)];switches=sum(a==1 and b==2 for a,b in zip(accepted_roles[:-1],accepted_roles[1:]))
        native_last=held[-1][1]if held else{};start_dist=float(native_last.get('primitive_observation_start_distance_m','nan'))
        terminal=[dict(sim_s=(ts-lo)*1e-9,fields=f)for ts,f,_ in c.messages('native/candidate_admission_status.csv',lo,hi)if f.get('admission_stage')=='terminal']
        negative=[v for v in terminal if v['fields'].get('result')=='unsafe'];positive=[v for v in terminal if v['fields'].get('committed')=='1']
        deadlock='有原生起点门槛证据'if last and last['fields'].get('event')=='primitive_observation_start_blocked_hold'else'未定：末态未提供可唯一绑定的起点20mm拒绝证据'
        row=dict(tag=tag,scene=r['generated_scene_index'],category=r['generated_category'],reached=r['reached'],decision_pending_s=seconds[0],toward_view_s=seconds[1],native_goal_motion_s=seconds[2],hold_s=seconds[3],moving_role_unresolved_s=seconds[4],pending_and_moving_s=float(dt[pending&moving].sum()),elapsed_less_pending_s=60-seconds[0],elapsed_less_idle_pending_s=60-float(dt[pending&~moving].sum()),accepted_goal_requests=int(goal_accept),accepted_view_requests=int(explore_accept),exploration_to_goal_switches=int(switches),last_hold=last,last_native=native_last,D3=deadlock,d_min_mm=r['d_min_m']*1000,final_distance_cm=r['final_distance_cm'],core_sha256=sha(c.path),time_partition_sums_to=60.)
        row.update(last_negative=None if not negative else negative[-1],last_commit=None if not positive else positive[-1],last_native_event=native_last.get('event'),last_repair_phase=native_last.get('repair_phase'),start_blocked_event_count=sum(f.get('event')=='primitive_observation_start_blocked_hold'for _,f,_ in held),all_toward_view_motion_s=float(dt[moving&(role==1)].sum()),all_native_goal_motion_s=float(dt[moving&(role==2)].sum()),decision_pending_idle_s=float(dt[pending&~moving].sum()),role_partition_scope='Exclusive primary table prioritizes pending decisions, including concurrent motion. Inclusive role-motion columns preserve that motion rather than claiming every pending interval is idle.')
        save(out/(tag+'.json'),dict(summary=row,decision_intervals=intervals,accepted_role_changes=sorted(changes)));rows.append(row);c.close();print('D5_ETP',r['generated_scene_index'],[round(v,3)for v in seconds],switches,flush=True)
    save(out/'summary.json',dict(rows=rows,registration_sha256=sha(p),deducted_wait_is_not_an_experimental_success_time=True))
if __name__=='__main__':run()
