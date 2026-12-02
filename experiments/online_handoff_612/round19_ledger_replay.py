"""Read-only R19 derivation from retained, identity-bound native evidence."""
import argparse,csv,gzip,json
from pathlib import Path
from bisect import bisect_right
from collections import Counter
from round19_protocol import stage
from run_round8_regression import load,save

def run(root,tag):
 out=stage(root);d=out/'ledger'/tag;old=load(d/'summary.json');ta=load(out/'ta'/(tag+'.json'));intervals=[]
 for c in ta['cycles']:
  phases=c.get('phase_records',[])
  begins=[int(p['ros_ns']) for p in phases if p.get('phase') in ('route_ready','scp_start')]
  ends=[int(p['ros_ns']) for p in phases if p.get('phase')=='scp_end']
  if begins and ends and max(ends)>=min(begins):intervals.append((min(begins),max(ends),'07_scp','in_progress','actual route-ready/SCP phase interval, plan='+str(c['plan'])))
  p=c.get('timeline',{});a=p.get('gcdf_ros_s');b=p.get('verdict_ros_s')
  if a is not None and b is not None and b>=a:intervals.append((round(a*1e9),round(b*1e9),'06_signing_veto_or_review','in_progress','actual GCDF dispatch through terminal admission, plan='+str(c['plan'])))
 req=[]
 for pair in ta.get('request_producer_records',{}).values():
  end=pair.get('end')
  if end is not None:req.append((int(end['ros_ns']),end))
 req.sort(key=lambda x:x[0]);times=[x[0] for x in req];sums=Counter();subs=Counter();repaired=Counter();rows=[]
 with gzip.open(d/'ticks.csv.gz','rt') as f:
  for t in csv.DictReader(f):
   code,phase,detail=t['ledger_cause'],t['ledger_phase'],t['ledger_detail'];at=int(t['measurement_ros_ns']);dt=(int(t['end_ros_ns'])-int(t['start_ros_ns']))/1e9
   if code=='12_unattributed':
    active=[x for x in intervals if x[0]<=at<=x[1]]
    if active:
     x=min(active,key=lambda x:0 if x[2].startswith('06') else 1);code,phase,detail=x[2:];repaired[code]+=dt
    else:
     i=bisect_right(times,at)-1
     if i>=0 and at-times[i]<=250_000_000:
      e=req[i][1];gate=e.get('gate','')
      if e.get('requested')=='0' and e.get('running')=='0' and gate not in ('','none'):
       code,phase,detail='08_request_or_named_block','', 'native producer-end gate='+gate+' requested=0 running=0; bounded to250ms after its actual record';repaired[code]+=dt
   t.update(ledger_cause=code,ledger_phase=phase,ledger_detail=detail);rows.append(t);sums[code]+=dt;subs[(code,phase,detail)]+=dt
 with gzip.open(d/'refined_ticks.csv.gz','wt') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 new=dict(old,exclusive_s={k:sums[k] for k in old['exclusive_s']},unattributed_s=sums['12_unattributed'],sum_error_s=abs(old['near_static_s']-sum(sums.values())),subconditions=[dict(cause=k,phase=p,detail=v,seconds=s) for (k,p,v),s in subs.most_common()],original_unattributed_s=old['unattributed_s'],reclassified_s=dict(repaired),refinement='Only previously unknown ticks: actual route-ready->last independent SCP-end interval, actual admission dispatch->terminal result, or <=250ms after an explicit idle producer-end gate. No silence or mode alone is relabeled. Source ledger remains preserved.')
 new['numeric_gate_pass']=new['unattributed_s']<=1 and new['sum_error_s']<=.1;save(d/'refined_summary.json',new);print(tag,'original/refined unknown_s',old['unattributed_s'],new['unattributed_s'],'fills',dict(repaired),flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('tags',nargs='+');a=p.parse_args()
 for t in a.tags:run(a.root,t)
