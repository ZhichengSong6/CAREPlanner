"""Post-hoc LV2 accounting: charge a completed computation to its actual result."""
import argparse,csv,gzip
from pathlib import Path
from zipfile import ZipFile
from bisect import bisect_right
from collections import Counter
from round19_protocol import stage
from round18_liveness import label
from slow_motion_attribution import messages
from run_round8_regression import load,save

def outcome(c):
 p=c.get('timeline',{});ref=c.get('native_publish_refusal');ends=c.get('scp_end_records',[])
 if ref:return 'i','MonitorStartRefusal.offer/'+ref['fields'].get('reason','unknown'),ref['at_ns']
 verdict=p.get('verdict_ros_s');finish=p.get('finish_ros_s')
 if verdict is not None:
  if c.get('signed'):return 'f','completed signed task reference',int(verdict*1e9)
  return 'e',str(p.get('gate'))+'/'+str(p.get('outcome')),int(verdict*1e9)
 failed=[r for r in ends if r.get('solved')=='0']
 if failed:
  r=failed[-1];status=r.get('status_full',r.get('status','unknown'))
  return ('e' if any(x in status for x in ('stale','future','not_fresh')) else 'd'),'SCP/'+status,int(r['ros_ns'])
 disposition=c.get('disposition','')
 if finish is not None and disposition.startswith('scp/'):
  return 'd',disposition,int(finish*1e9)
 if c.get('route',{}).get('success')=='0' and finish is not None:return 'c','route/'+str(c['route']),int(finish*1e9)
 return None

def run(root,tag):
 out=stage(root);ta=load(out/'ta'/(tag+'.json'));cycles=sorted((r for r in ta['cycles'] if 'start_ns' in r),key=lambda r:r['start_ns']);starts=[r['start_ns'] for r in cycles]
 tasks=[r for r in cycles if r.get('generated_reference') or r.get('selection',{}).get('repair')=='0' and r.get('selection',{}).get('probe')=='0'];ts=[r['start_ns'] for r in tasks]
 with ZipFile(out/'retained'/tag/'native_original.zip') as z:regimes=list(messages(z,'regime_summary'))
 rt=[t for t,f in regimes];ticks=list(csv.DictReader(gzip.open(out/'ledger'/tag/'ticks.csv.gz','rt')));groups=[];current=[]
 for tick in ticks:
  if current and int(tick['start_ros_ns'])>int(current[-1]['end_ros_ns'])+1000:groups.append(current);current=[]
  current.append(tick)
 if current:groups.append(current)
 total=Counter();maxrun=Counter();episodes=[];reasons=Counter()
 for rows in groups:
  duration=(int(rows[-1]['end_ros_ns'])-int(rows[0]['start_ros_ns']))/1e9
  if duration<2:continue
  book=Counter();timeline=[];prev=None;length=0.
  for tick in rows:
   t=int(tick['measurement_ros_ns']);i=bisect_right(starts,t)-1;c=cycles[i] if i>=0 else None;j=bisect_right(ts,t)-1;a=tasks[j] if j>=0 else None;ri=bisect_right(rt,t)-1
   mode=regimes[ri][1].get('mode',regimes[ri][1].get('state')) if ri>=0 else None
   result=outcome(c) if c else None
   # Computation owns only its measured start -> terminal result interval.
   # Its terminal category can be known later offline; no fictitious signing.
   if c and result and c['start_ns']<=t<=result[2]:code,why,_=result
   else:
    code,why=label(tick,c,a,mode)
    if code=='h' and c and c.get('native_publish_refusal'):
     code='i';why='actual withheld candidate/'+c['native_publish_refusal']['fields'].get('reason','unknown')
   dt=(int(tick['end_ros_ns'])-int(tick['start_ros_ns']))/1e9
   if prev==code:length+=dt
   else:
    if prev is not None:maxrun[prev]=max(maxrun[prev],length)
    prev=code;length=dt
   book[code]+=dt;reasons[code+'/'+why]+=dt
   if not timeline or (timeline[-1]['code'],timeline[-1]['why'],timeline[-1]['plan'])!=(code,why,c.get('plan') if c else None):
    timeline.append(dict(at_ns=t,code=code,why=why,plan=c.get('plan') if c else None,active_families=c.get('active_families') if c else None,summary=c.get('latest_summary') if c else None))
  if prev is not None:maxrun[prev]=max(maxrun[prev],length)
  total.update(book);episodes.append(dict(start_ns=int(rows[0]['start_ros_ns']),end_ns=int(rows[-1]['end_ros_ns']),seconds=duration,seconds_by_cause=dict(book),timeline=timeline))
 h=total['h'];seconds=sum(total.values());long=[e for e in episodes if e['seconds']>5]
 result=dict(tag=tag,stagnation_s=seconds,seconds_by_cause={k:total[k] for k in 'abcdefghi'},max_continuous_by_cause_s=dict(maxrun),reason_seconds=dict(reasons),episodes=episodes,
  gate_1=max(maxrun['a'],maxrun['b'])<=1.5,gate_2_h=h<=.1*seconds,
  long_stagnation_exclusively_c_to_g=all(not any(e['seconds_by_cause'].get(k,0)>0 for k in 'abhi') for e in long),
  sum_error_s=seconds-sum(e['seconds'] for e in episodes),
  attribution='Observed computation start/end interval charged to its recorded eventual result. Computations with no proven terminal marker stay h. No missing IIS family or SCP-monitor paired margin is invented.')
 save(out/'lv2/online'/(tag+'.json'),result);print(tag,'LV2',result['seconds_by_cause'],flush=True);return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)
