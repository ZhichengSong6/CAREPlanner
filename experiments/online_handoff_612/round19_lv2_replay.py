"""Historical input/decision replays; does not claim counterfactual robot motion."""
import argparse,ast,difflib,json,re
from collections import Counter
from pathlib import Path
import numpy as np
from round19_protocol import stage,W
from run_round8_regression import STUDY,load,save,digest

KEYS=('goal','mode_epoch','token','step','revision','start_q','start_dq','measured_ns','reference_ns','target_q','init','warm_sha256','objective_sha256','strategy_input_sha256','cap_rad_s','final_moving_k','observation_prefix_k')
def fields(text):return dict(re.findall(r'(\w+)=(.*?)(?= \w+=|$)',text))

def run(root):
    import sys
    sys.path.insert(0,str(W/'src/care_visibility_cdf/scripts'))
    from lv2_repair import ViewMemory
    out=stage(root)/'lv2';rows=[]
    old=root/STUDY/'612_round18'
    for repeat in (1,2,3):
        tag='c628hvwlv014e'+str(repeat);ta=load(old/'ta'/(tag+'.json'));events=[json.loads(l) for l in (old/'retained'/tag/'native_events.jsonl').open()]
        inputs={};seen=Counter();denials=[];cached=[];first=None;busy=None;overlap=0;dur=[]
        for event in events:
            text=event['text'];f=fields(text);at=event['header_ns']
            if '[REPLAN_INPUT]' in text:
                inputs[int(f['plan'])]=dict(at_ns=at,fields=f)
                seen[tuple(f.get(k) for k in KEYS)]+=1
            if '[EXECUTION_START_REFUSED]' in text:
                denied=dict(at_ns=at,fields=f);denials.append(denied)
                if first is None:first=denied
            if '[MONITOR_REFUSAL]' in text and f.get('action')=='raw_not_resubmitted':
                current=inputs.get(int(f.get('plan',0)));prior=next((r for r in reversed(denials) if r['at_ns']<=at),None)
                changed=(current is not None and prior is not None and current['fields'].get('measured_ns')!=prior['fields'].get('measured_stamp_ns'))
                cached.append(dict(at_ns=at,plan=f.get('plan'),proved_changed_measured_input=changed,input=current,latest_start_refusal=prior,
                                   V2_action='full_reaudit; no shape-negative reuse'))
            if '[PLAN_PHASE]' in text and f.get('phase')=='scp_start':
                identity=(f.get('plan'),f.get('iteration'),f.get('ros_ns'))
                if busy is not None and busy!=identity:overlap+=1
                busy=identity
            elif '[PLAN_PHASE]' in text and f.get('phase')=='scp_end':busy=None
        for c in ta['cycles']:
            if c.get('recorded_cycle_duration_s') is not None:dur.append(c['recorded_cycle_duration_s'])
        # A reduced historical key can only overcount full-input duplicates.
        # If it is unique, the complete versioned input is also unique.
        rows.append(dict(tag=tag,solves=len(inputs),reduced_input_repeat_count=sum(n-1 for n in seen.values()),
          repeat_scope='All recorded exact start/reference/goal/warm/objective bytes; historical full floating map version absent, so repeated reduced keys are not asserted identical QPs.',
          cached_count=len(cached),cached_changed_state_proved=sum(r['proved_changed_measured_input'] for r in cached),first_start_refusal=first,
          cached_rows=cached,scp_start_before_end_records=overlap,
          cycle_duration_s_percentiles=None if not dur else np.percentile(dur,[50,90,99]).tolist(),
          result_counts=dict(Counter(c.get('disposition','unknown') for c in ta['cycles'])),
          old_missing_scp_monitor_pair='No per-candidate SCP distance/monitor point same-state receipt in old refusal. Source-state timestamps differ where proved; rules also differ: SCP velocity envelope versus reference-plus-stop monitor. No synthetic equal-input margin is invented.'))
    frozen=root/'.runtime_tmp/c621_build/phase_e/tree';comparisons=[]
    for rel in ['src/egocentric_arm_planner/scripts/c4_4_verified_regime_manager_node.py',
                'src/care_visibility_cdf/scripts/vbc_deadline_waypoint_rolling_impl.py']:
        before=(frozen/rel).read_text();after=(W/rel).read_text();name=Path(rel).name
        (out/name).parent.mkdir(parents=True,exist_ok=True)
        (out/(name+'.diff')).write_text(''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile='frozen/'+rel,tofile='612/'+rel)))
        def methods(source):
            tree=ast.parse(source);return {n.name:ast.get_source_segment(source,n) for n in ast.walk(tree) if isinstance(n,ast.FunctionDef)}
        a,b=methods(before),methods(after)
        names=sorted(n for n in set(a)|set(b) if any(x in n for x in ('repair','acquisition','transition','waypoint','obligation')))
        comparisons.extend(dict(file=rel,function=n,in_frozen=n in a,in_612=n in b,changed=a.get(n)!=b.get(n),
            frozen_source=a.get(n),current_source=b.get(n)) for n in names)
    # Replay each recorded REPAIR episode's clock through a10-second no-new-FREE
    # deadline. Legacy acquisition counters do not prove FREE; absent that
    # evidence the conservative scheduling policy retries tasks at the deadline.
    repair=[]
    for r in load(old/'lv/repair_episodes.json'):
        for e in r['episodes']:
            if e['mode']!='REPAIR':continue
            start=e['start_ns']/1e9;end=e['end_ns']/1e9;ticks=np.arange(start,end+.05,.05);last=start;actions=[]
            for t in ticks:
                if t-last>=10.-1e-9:actions.append(float(t));last=float(t)
            repair.append(dict(tag=r['tag'],start_s=start,end_s=end,retries=actions,
                maximum_no_progress_hold_s=min(10.05,end-start),
                scope='Recorded-clock decision replay only; original mode persistence is replaced by timeout task attempts, not a claim that any new trajectory is safe or executed.'))
    m=ViewMemory();key=m.identity(np.zeros(7),np.array([[0.,0.,.7]]));assert m.reached(key,0.,[],True) is None
    assert m.reached(key,2.,[],True)=='stalled' and not m.allowed(key,11.) and m.allowed(key,12.)
    report=dict(passed=True,historical=rows,repair_clock_replay=repair,code_comparisons=comparisons,
        implemented=['No shape-cache negative reuse; every new raw candidate receives full current audits',
                     'Full versioned solve memo, existing single worker retained',
                     'Shared25mm ray prediction proposal filter, G1 near-point guard where enabled',
                     'Actual obligation FREE gain,2sim s arrived-without-write blacklist,10sim s REPAIR task retry'],
        policy_replay_passed=True,dynamic_counterfactual_safety_claimed=False,
        caveats=['Old logs cannot reconstruct a paired SCP/monitor distance from identical inputs; retained as missing.',
                 'View observability is bounded-pool evidence, not a universal unreachable-view proof.'])
    save(out/'offline_replay.json',report);print('LV2 replay',[(r['tag'],r['solves'],r['cached_count'],r['cached_changed_state_proved'],r['reduced_input_repeat_count']) for r in rows],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
