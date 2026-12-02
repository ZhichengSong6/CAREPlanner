"""Inventory every retained R16-R18 native tracker stream, including unscored runs."""
import argparse,json,re
from pathlib import Path
from zipfile import ZipFile
from round19_protocol import stage
from run_round8_regression import STUDY,load,save
from score_tracking_stops import joined_stop_events
from replay_f3_braking_decision import brake_parameters

def run(root):
 out=stage(root)/'r1';pool=load(out/'online_pool.json');covered={(x['tag'],x['decision_ns']) for x in pool['records']};rows=[];seen=set()
 paths=[]
 for n in (16,17,18):
  paths.extend((root/STUDY/('612_round'+str(n))/'retained').glob('*/native_original.zip'))
  paths.extend((root/'.runtime_tmp').glob('c6'+str(10+n)+'*/baseline/fixed/runtime/*live_*.zip'))
 for p in sorted(paths):
  stat=p.stat();identity=(stat.st_dev,stat.st_ino)
  if identity in seen:continue
  seen.add(identity);tag=p.parent.name if p.name=='native_original.zip' else p.stem.split('_live_',1)[1]
  if any(x['tag']==tag for x in rows):continue
  with ZipFile(p) as z:
   if 'logs/low_level_tracker.log' not in z.namelist():continue
   text=z.read('logs/low_level_tracker.log').decode(errors='replace');canonical=''
   number=int(tag[2:4])-10
   eventfile=root/STUDY/('612_round'+str(number))/'retained'/tag/'native_events.jsonl'
   if eventfile.exists():
    canonical='\n'.join(json.loads(l)['text'] for l in eventfile.open() if '[TRACKING_STOP_SWEEP]' in l)
   try:events=joined_stop_events(text,canonical)
   except ValueError as e:rows.append(dict(tag=tag,archive=str(p),error=str(e)));continue
   if not events:rows.append(dict(tag=tag,archive=str(p),events=0,uncovered=[]));continue
   try:accel,_=brake_parameters(text,['joint1','joint2','joint3','joint4','wrist_joint1','wrist_joint2','wrist_joint3'])
   except ValueError:accel=None
   unknown=[e for e in events if (tag,e.get('decision_ros_ns',e['stamp_ns'])) not in covered]
   rows.append(dict(tag=tag,archive=str(p),events=len(events),acceleration=accel,uncovered=unknown))
   print(tag,len(events),'uncovered',len(unknown),flush=True)
 save(out/'native_brake_inventory.json',dict(rows=rows,existing_components=len(pool['records']),
   uncovered_mainline_events=sum(len(r.get('uncovered',[])) for r in rows if r.get('acceleration')==[.5]*7),
   parse_errors=sum('error' in r for r in rows),scope='All available unique retained native ZIP tracker logs in R16-R18, not just metrics directories. Unscored and outside-formal-interval events are explicit.'))
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
