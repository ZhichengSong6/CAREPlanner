"""Repeat F with complete passive request/receipt capture; original F trials retained."""
import argparse,fcntl,os
from pathlib import Path
from run_round8_regression import STUDY,load,immutable
from run_round11_b import run
from run_round16_windows import safety_check,smoke_check
from project_storage_budget import record

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--repeat',type=int,choices=[1,2,3],default=1);p.add_argument('--smoke',action='store_true');a=p.parse_args();root=a.workspace;out=root/STUDY/'612_round16'
 original=load(out/'f_windows/preregistration.json')
 native=load(out/'c/native_resume.json')
 rows=[dict(row,series='f_verified',group='FvSmoke' if row['group'].endswith('Smoke') else 'Fv',passive_capture_repair=True,
        pipeline=native['pipeline'],native_record='native_resume.json') for row in original['rows']]
 immutable(out/'f_verified/preregistration.json',dict(rows=rows,reason='Original F control flags and checksum-recovered sources; native executables rebuilt after explicit cache deletion. Passive Header/request/rosout capture added; prior F cohort retained.',
     smoke='Fresh20sim smoke required after reconstruction, outside task-window cap. Main repeat records stay separate from original F.'))
 with (root/STUDY/'612_round11/gazebo_series.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if (out/'online_stop.json').exists():raise RuntimeError('Global online stop active')
  record(root,reserve=3_000_000_000,label='F_verified_before')
  if not a.smoke:
   checks=list((out/'f_verified/smoke').glob('c626fvsmoke*.json'))
   if not any(load(f)['passed'] for f in checks):raise RuntimeError('Rebuilt F smoke has not passed')
  os.environ['CARE_DIAG_REBIND_RETAINED_MANIFEST']='true'
  result=run(root,('f_verified','FvSmoke' if a.smoke else 'Fv','014','baseline',a.repeat),study_number=16);print(result,flush=True)
  if not result.get('armed') or not result.get('archive_sha256'):
   raise RuntimeError('Startup failed before a complete physical exposure; retain attempt and repair before retry')
  safety_check(root,result,smoke=a.smoke,series='f_verified')
  if a.smoke:print(smoke_check(root,result['tag'],'f_verified'),flush=True)
  record(root,label='F_verified_after')
