"""Three 30sim-second affinity comparisons after the immutable mapper change."""
import argparse,fcntl,subprocess
from pathlib import Path
import round15_host_runs as donor
from run_round16_windows import prepare as window_prepare
from run_round8_regression import STUDY,load,immutable,save

def prepare(root):
 out=window_prepare(root,'f_windows');template=load(out/'f_windows/preregistration.json')['rows'][-1]
 rows=[dict(template,series='d',group='D'+variant.upper(),host_probe=True,probe_sim_s=30,
             idle=False,full_contacts=True,affinity_variant=variant) for variant in ('a','b','c')]
 for row in rows:row['repeat']=1
 path=out/'d/preregistration.json';immutable(path,dict(rows=rows,scope='30sim-second normal task, same F1-F5 stack, affinity only'))
 return path,rows

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--group',choices=['DA','DB','DC'],required=True);p.add_argument('--refresh',action='store_true');a=p.parse_args()
 out=a.workspace/STUDY/'612_round16/d';out.mkdir(parents=True,exist_ok=True)
 if not (out/'topology.txt').exists():
  (out/'topology.txt').write_bytes(subprocess.check_output(['lscpu','-e=CPU,CORE,SOCKET,MAXMHZ']))
 donor.prepare=prepare
 with (a.workspace/STUDY/'612_round11/gazebo_series.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (out.parent/'online_stop.json').exists():raise RuntimeError('Global online stop active; topology read only')
  result=donor.run(a.workspace,a.group,a.refresh)
  from score_hard_floor import score
  from round15_execution_negatives import screen_window
  tag=result['tag'];clock=result['clock'];lo=clock['arm_clock_ns']
  from score_world_contacts import contacts_reader,score as contact_score
  contact_root=out.parent/'contacts';message,schema=contacts_reader(contact_root)
  contact=contact_score(a.workspace,contact_root,tag,message,schema,interval_ns=(lo,lo+30_000_000_000))
  save(contact_root/tag/'window.json',contact)
  negative=screen_window(a.workspace,tag,study_number=16)
  physical=score(a.workspace,tag,out/'floor'/tag,interval_ns=(lo,lo+30_000_000_000))
  reasons=[]
  if contact.get('moving_robot_contact_frames',0):reasons.append('contact')
  if negative['online_stop']:reasons.append('nominal_after_negative_below_h')
  if physical['d_min_m']<.005:reasons.append('measured_floor_violation_current_table')
  if reasons:
   save(out.parent/'online_stop.json',dict(tag=tag,reasons=reasons));raise RuntimeError('Global online stop: '+repr(reasons))
  save(out/(a.group+'_definition.json'),dict(variant=a.group[-1].lower(),scope='Most CPU-active Gazebo TID pinned after first complete interval; all other Gazebo TIDs repinned each second. No controller or map data changed.'))
