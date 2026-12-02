"""Read-only stagnation attribution; no predicted outcomes are treated as executed."""
import argparse,csv,gzip
from bisect import bisect_right
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
from round18_protocol import stage,enabled
from run_round8_regression import STUDY,load,save
from slow_motion_attribution import messages

TAGS=['c627'+g+'014e'+str(i) for g in ('gf','gm') for i in (1,2,3)]

def label(tick,cycle,attempt=None,mode=None):
    t=int(tick['measurement_ros_ns']);task=attempt
    # A task attempt is reference generation, not a timer wakeup or a repair hold.
    if task and 0<=t-task['start_ns']<=1_000_000_000:
        cycle=task
        p=cycle.get('timeline',{});verdict=p.get('verdict_ros_s');finished=p.get('finish_ros_s')
        if cycle.get('signed') and verdict is not None and t>=verdict*1e9:
            return 'f','signed reference: '+tick['reason']
        if verdict is not None and t>=verdict*1e9 and p.get('outcome')!='safe':
            return 'e',str(p.get('gate'))+'/'+str(p.get('outcome'))
        ended=[r for r in cycle.get('scp_end_records',[]) if int(r['ros_ns'])<=t]
        if ended and ended[-1].get('solved')=='0':
            status=ended[-1].get('status_full',ended[-1].get('status','unrecorded'))
            if any(x in status for x in ('not_fresh','stale','future')):return 'e','native SCP input freshness: '+status
            return 'd','native SCP end: '+status
        if any(x.get('infeasible') for x in cycle.get('hard_qp_certificates',[])) and finished is not None and t>=finished*1e9:
            return 'd','hard QP: '+','.join(sorted({f for x in cycle['hard_qp_certificates'] for f in x.get('families',[])}))
        if cycle.get('disposition','').startswith('scp/') and finished is not None and t>=finished*1e9:
            if any(x in cycle['disposition'] for x in ('not_fresh','stale','future')):return 'e',cycle['disposition']
            return 'd',cycle['disposition']
        withheld=cycle.get('native_publish_refusal')
        if withheld and t>=withheld['at_ns']:
            return 'h','LocalSparseSCPPlanner::publishCandidateTrajectory/MonitorStartRefusal::offer: '+withheld['fields'].get('reason','unrecorded')+'; no new admission audit was run'
        phases=[r for r in cycle.get('phase_records',[]) if int(r.get('ros_ns',0))<=t]
        phase=phases[-1].get('phase') if phases else None
        if phase=='scp_start':return 'h','LocalSparseSCPPlanner::workerLoop/solveSparseSubproblem in progress'
        if phase=='scp_end':return 'h','workerLoop post-solve geometry/next-SCP-iteration or admission preparation in progress'
        if phase=='route_ready':return 'h','workerLoop waiting for local GCDF batch after route_ready'
        return 'h','Recorded task attempt; no completed admissible outcome yet (legacy phase boundary unavailable)'
    if tick['ledger_cause'].startswith('02'):return 'g',tick['reason']
    if mode=='REPAIR' or (mode is None and cycle and cycle.get('selection',{}).get('repair')=='1'):
        return 'a','repair_mode_ / '+tick['reason']
    if tick['ledger_cause'].startswith('09'):return 'b',tick['reason']
    return 'h','recorded '+tick['ledger_cause']+'/'+tick['reason']

def analyse(root,tag):
    old=root/STUDY/'612_round17';ta=load(old/'ta'/(tag+'.json'));cycles=sorted((c for c in ta['cycles'] if 'start_ns' in c),key=lambda c:c['start_ns']);starts=[c['start_ns'] for c in cycles]
    tasks=[c for c in cycles if c.get('generated_reference')];task_starts=[c['start_ns'] for c in tasks]
    with ZipFile(old/'retained'/tag/'native_original.zip') as z:
        regime=list(messages(z,'regime_summary'));acq=list(messages(z,'visibility_acquisition_summary'))
    regime_starts=[r[0] for r in regime]
    rows=list(csv.DictReader(gzip.open(old/'ledger'/tag/'ticks.csv.gz','rt')));groups=[];current=[]
    for row in rows:
        # The source ledger already contains ONLY measured near-static ticks.
        # near_static_hold distinguishes held from executing slowly, not motion.
        if current and int(row['start_ros_ns'])>int(current[-1]['end_ros_ns'])+1_000:
            groups.append(current);current=[]
        current.append(row)
    if current:groups.append(current)
    episodes=[];totals=Counter();reasons=Counter()
    for ticks in groups:
        duration=(int(ticks[-1]['end_ros_ns'])-int(ticks[0]['start_ros_ns']))/1e9
        if duration<2:continue
        book=Counter();trace=[]
        for tick in ticks:
            t=int(tick['measurement_ros_ns']);i=bisect_right(starts,t)-1;c=cycles[i] if i>=0 else None
            ti=bisect_right(task_starts,t)-1;ri=bisect_right(regime_starts,t)-1
            task=tasks[ti] if ti>=0 else None
            mode=regime[ri][1].get('mode',regime[ri][1].get('state')) if ri>=0 else None
            code,why=label(tick,c,task,mode);dt=(int(tick['end_ros_ns'])-int(tick['start_ros_ns']))/1e9
            book[code]+=dt;reasons[code+' / '+why]+=dt
            if not trace or (trace[-1]['plan'],trace[-1]['code'],trace[-1]['why'])!=(c.get('plan') if c else None,code,why):
                trace.append(dict(at_ns=t,plan=c.get('plan') if c else None,code=code,why=why,
                   selection=c.get('selection') if c else None,snapshot=c.get('latest_summary') if c else None))
        totals.update(book);episodes.append(dict(start_ns=int(ticks[0]['start_ros_ns']),end_ns=int(ticks[-1]['end_ros_ns']),seconds=duration,seconds_by_cause=dict(book),timeline=trace))
    changes=[];previous=None
    for t,f in regime:
        mode=f.get('mode',f.get('state','unknown'))
        if mode!=previous:changes.append(dict(at_ns=t,mode=mode,fields=f));previous=mode
    result=dict(tag=tag,stagnation_s=sum(totals.values()),seconds_by_cause={k:totals[k] for k in 'abcdefgh'},
       unidentified_s=0.,sum_error_s=sum(totals.values())-sum(e['seconds'] for e in episodes),episodes=episodes,
       reason_seconds=dict(reasons),mode_changes=changes,acquisition_last=acq[-1] if acq else None,
       limitations=['h includes explicitly recorded in-progress computation, not an unknown safety rejection.',
          'Historical producer identity and independent SCP end markers are unavailable; no counterfactual motion is inferred.',
          'Mode comes from the latest actual regime publication; its20Hz sampling may lag a transition.'],
       actual_generated_task_references=ta['generated_task_references'])
    save(stage(root)/'lv/offline'/(tag+'.json'),result)
    print(tag,dict(totals),flush=True);return result

def run(root):
    enabled('CARE_ROUND18_LV_TRACE');results=[analyse(root,t) for t in TAGS]
    save(stage(root)/'lv/offline/summary.json',[dict(tag=r['tag'],seconds_by_cause=r['seconds_by_cause'],stagnation_s=r['stagnation_s'],mode_changes=r['mode_changes']) for r in results])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);a=p.parse_args();run(a.workspace)
