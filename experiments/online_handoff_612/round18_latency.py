"""Derive dual-clock latencies from actual native phase and owner receipts."""
import argparse,json
from collections import defaultdict,Counter
from pathlib import Path
from round18_protocol import stage
from run_round8_regression import load,save
from round11_dual_clock import ClockPairs
from round17_latency import stats,fields

def run(root,tag):
 out=stage(root);mf=next(out.glob('*/metrics/'+tag+'/metrics.json'));m=load(mf);folder=mf.parents[2]
 lo=m['clock']['arm_clock_ns'];hi=lo+round(m['clock']['target_sim_duration_s']*1e9)
 timeline=load(mf.parent/'window_scores'/(tag+'.json'))['timeline']
 clock=ClockPairs.load(folder/'timing'/tag/'clock_pairs.csv')
 events=[json.loads(s) for s in (out/'retained'/tag/'native_events.jsonl').open()]
 phase=[fields(e['text']) for e in events if '[PLAN_PHASE]' in e['text']]
 first={r['execution_stamp_ns']:r['first_nonzero_command_ns'] for r in load(mf.parent/(tag+'_start_motion.json'))['owners'] if r.get('first_nonzero_command_ns') is not None}
 candidates={r['audit_tx']:r for r in timeline['candidates']};samples=defaultdict(list);missing=Counter();cycles=[];slacks=[]
 def interval(a,b,name):
  if a is None or b is None:missing[name+'/missing']+=1;return None
  if b<a:missing[name+'/nonmonotonic']+=1;return None
  try:v=clock.interval(round(a*1e9),round(b*1e9)) if a!=b else dict(ros_s=0.,wall_s=0.)
  except (ValueError,ZeroDivisionError):missing[name+'/clock_boundary']+=1;return None
  for key,field in [('sim_s','ros_s'),('wall_s','wall_s')]:samples[name+'/'+key].append(v[field])
  return v
 for p in timeline['plans']:
  if not lo<=round(p['start_ros_s']*1e9)<=hi:continue
  n=str(p['plan']);pp=[f for f in phase if f.get('plan')==n]
  def at(name,last=False):
   times=sorted({int(f['ros_ns'])/1e9 for f in pp if f.get('phase')==name})
   return times[-1 if last else 0] if times else None
  ready=at('route_ready');start=at('scp_start');end=at('scp_end',True)
  triggers=[int(f['ros_ns'])/1e9 for f in phase if f.get('phase')=='trigger' and f.get('next_plan_hint')==n and (ready is None or int(f['ros_ns'])/1e9<=ready)]
  trigger=max(triggers) if triggers else None;c=candidates.get(p.get('audit_tx'),{});owner=p.get('exec_ns');command=first.get(owner)
  record=dict(plan=p['plan'],trigger_source='latest actual trigger with matching next_plan_hint',scp_end_source='last independent native scp_end, not candidate header',stages={})
  for a,b,name in [(trigger,ready,'trigger_route'),(ready,start,'route_scp'),(start,end,'scp'),(c.get('gcdf_ros_s'),c.get('vbc_ros_s'),'gcdf'),(c.get('vbc_ros_s'),c.get('verdict_ros_s'),'vbc'),(owner/1e9 if owner else None,command/1e9 if command else None,'signed_nonzero')]:record['stages'][name]=interval(a,b,name)
  cycles.append(record)
 for t in timeline['trajectories']:
  if not lo<=t['exec_ns']<=hi or not t.get('next_in_window'):continue
  command=first.get(t.get('next_exec_ns'));brake=t.get('brake_ros_s');accepted=t.get('tracker_accept_ros_s')
  if command is None or brake is None:missing['handoff_missing']+=1;continue
  wall=None
  if accepted is not None:
   try:wall=brake-accepted-clock.interval(round(accepted*1e9),command)['wall_s']
   except (ValueError,ZeroDivisionError):missing['handoff_clock_boundary']+=1
  slacks.append(dict(owner=t['exec_ns'],successor=t['next_exec_ns'],sim_s=brake-command/1e9,wall_rtf1_s=wall))
 result=dict(tag=tag,stages={k:stats(v) for k,v in samples.items()},cycles=cycles,handoffs=slacks,missing=dict(missing),
   nonpositive_sim=sum(r['sim_s']<=0 for r in slacks),nonpositive_wall=sum(r['wall_rtf1_s'] is not None and r['wall_rtf1_s']<=0 for r in slacks),
   executable_prefix_s=stats([t['prefix_ros_s'] for t in timeline['trajectories'] if lo<=t['exec_ns']<=hi]),
   scope='Native identity-bound phase/owner receipts. Missing exact phases remain missing; no compute-start fallback or wall deadline substitution.')
 save(out/'lt'/(tag+'.json'),result);print(tag,'latency phases',len(cycles),'handoffs',len(slacks),flush=True);return result

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)
