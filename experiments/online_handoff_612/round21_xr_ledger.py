"""Observed replay outcomes and exact cell histories; no counterfactual verdicts."""
import argparse,json,re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from round21_protocol import stage
from run_round8_regression import STUDY,load,save
from slow_motion_attribution import messages
from audit_mount_envelope import replay

def cell_id(fields):
 text=fields.get('blocker_cell','none')
 try:
  xyz=[int(x) for x in text.split(',')]
  return int(np.ravel_multi_index(tuple(xyz),(38,38,23))) if len(xyz)==3 else None
 except (ValueError,TypeError):return None

def run(root,tag):
 out=stage(root);m=load(next(out.glob('*/metrics/'+tag+'/metrics.json')));lo=m['clock']['arm_clock_ns'];hi=lo+round(m['clock']['target_sim_duration_s']*1e9)
 entry=next(x for p in out.glob('*/attempts/*.json') for x in load(p) if x.get('tag')==tag);repeat=entry['registered']['repeat'];donor='c629exg014e'+str(repeat)
 events=[json.loads(l) for l in (out/'xr/events'/(tag+'.jsonl')).open()];events=[e for e in events if lo<=e['ros_ns']<=hi]
 offers=[e for e in events if e['event']=='reference_offer'];audits=[e for e in events if e['event']=='audit_result'];status=Counter();stops=[]
 with ZipFile(out/'retained'/tag/'native_original.zip') as z:
  for at,f in messages(z,'execution_vbc_summary'):
   if not lo<=at<=hi:continue
   if f.get('unified_check') not in (None,'pass'):stops.append(dict(ros_ns=at,relative_s=(at-lo)/1e9,kind='execution_audit',fields=f))
  tracker=list(messages(z,'tracker_summary'));last=None;transition=[]
  for at,f in tracker:
   if not lo<=at<=hi:continue
   key=(f.get('execution_state'),f.get('source'))
   if key!=last:
    transition.append(dict(ros_ns=at,relative_s=(at-lo)/1e9,state=key[0],source=key[1],owner=f.get('execution_stamp_ns')));last=key
 for e in audits:
  f=e['fields'];status[(f.get('result'),f.get('committed'),f.get('safety_gate'),f.get('failure_kind'),f.get('unified_check'))]+=1
  if f.get('committed')!='1':stops.append(dict(ros_ns=e['ros_ns'],relative_s=(e['ros_ns']-lo)/1e9,kind='precommit_audit',fields=f,reference_start=e['reference_start'],coefficient=e.get('coefficient',1.)))
 for e in (json.loads(l) for l in (out/'retained'/tag/'native_events.jsonl').open()):
  if '[EXECUTION_START_REFUSED]' in e['text'] and lo<=e['header_ns']<=hi:
   f=dict(re.findall(r'([A-Za-z_][\w]*)=([^\s]+)',e['text']));stops.append(dict(ros_ns=e['header_ns'],relative_s=(e['header_ns']-lo)/1e9,kind='tracker_start_refusal',fields=f))
 histories={}
 for name,folder,t in [('XG',root/STUDY/'612_round19',donor),('XR',out,tag)]:
  with np.load(folder/'cache'/(t+'_grids.npz')) as z:stamps=z['stamps'].copy();states=z['states'].copy();versions=z['source_versions'].copy()
  dm=load(next(folder.glob('*/metrics/'+t+'/metrics.json')));histories[name]=(stamps,states,versions,dm['clock']['arm_clock_ns'])
 decay=load(out/'decay'/(tag+'.json'));rolled={x['cell'] for x in decay['events'] if x['relative_s']>=69.}
 cells=set()
 for e in stops:
  cell=cell_id(e['fields']);e['cell']=cell
  if cell is None:continue
  cells.add(cell);e['cell_history']={};e['rolled_back_after69']=cell in rolled
  for name,(stamps,states,versions,arm) in histories.items():
   first=np.flatnonzero(states[:,cell]==1);e['cell_history'][name]=dict(first_FREE_relative_s=(int(stamps[first[0]])-arm)/1e9 if len(first) else None)
  stamp=int(e['fields'].get('map_stamp_ns',0));version=int(e['fields'].get('map_version',0));stamps,states,versions,_=histories['XR'];matches=np.flatnonzero((stamps==stamp)&(versions==version))
  e['actual_input_cell_state']=int(states[matches[0],cell]) if len(matches) else None
  e['input_join']='exact stamp and source version' if len(matches) else 'No exact version in this event; no nearest-frame substitution'
 record=dict(tag=tag,donor=donor,offers=len(offers),coefficient_offers=dict(Counter(str(e.get('coefficient',1.)) for e in offers)),audit_outcomes=[dict(result=k[0],committed=k[1],gate=k[2],failure=k[3],unified=k[4],count=v) for k,v in status.items()],
  last_reference_phase_s=offers[-1]['start'] if offers else 0.,reference_duration_s=float(np.load(load(out/'xa/laws'/('R2' if entry['registered'].get('r2_table') else 'old')/str(repeat)/'eligibility.json')['reference_file'])['t'][-1]),
  stop_events=sorted(stops,key=lambda e:e['ros_ns']),tracker_transitions=transition,blocking_cells=sorted(cells),
  max_handoff_rebase_rad=max((float(e['fields'].get('handoff_rebase_shift_inf','0')) for e in audits),default=0.),
  limitations=['Original continuity admission may rebase a segment; actual shift is recorded rather than silently claiming exact geometric replay.',
  'Audit event without a unique map source version remains unjoined; FREE status is never inferred from a nearby map.',
  'Missing numeric constraint rows are not synthesized from the label of an audit refusal.'])
 save(out/'xr/ledger'/(tag+'.json'),record);print(tag,'XR phase',record['last_reference_phase_s'],'stops',len(stops),'cells',len(cells),flush=True);return record

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)
