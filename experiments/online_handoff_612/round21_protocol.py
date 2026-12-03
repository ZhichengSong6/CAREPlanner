"""Round21 diagnostic protocol; no mainline table or bootstrap assumption change."""
import argparse,os,time
from pathlib import Path
from run_round8_regression import STUDY,load,save,immutable,digest
from project_storage_budget import record
W=Path(__file__).resolve().parents[2]
R1='77d983bfbdcbcecf5f72c8be97666a6e0e602b6dc75782628e53a8d08a616193'
R2='28114faa380896d85c411ea14fcde75a48e288110ae401d76994db99a0ae0357'
def stage(root):
 p=Path(root)/STUDY/'612_round21';p.mkdir(parents=True,exist_ok=True);return p
def enabled(flag):
 if os.environ.get(flag)!='true':raise RuntimeError(flag+' defaults off')
def enroll(root):
 p=stage(root)
 if digest(W/'src/care_confidence_map/config/brake_start_envelope_r1.json')!=R1:raise ValueError('Approved R1 changed')
 immutable(p/'protocol.json',dict(baseline='e850a4e',mainline_R1=R1,R2_report_only=R2,release_components=False,
  h_m=.005,acceleration_rad_s2=[.5]*7,mainline_prior_file='graduated_initial_prior_100mm_map.yaml',mainline_prior_cells=291,
  first_gazebo_max_bytes=78000000000,limit_bytes=100000000000,pause_new_starts_bytes=92000000000,reserve_bytes=10000000000,
  formal_start_limit=13,order=['XRprime3','LV4_3','XDg3','conditional'],native_safety_timers_always_enabled=True,
  conditional_order=['LV4_arrival_triggers_LV4_R2_3','XRprime_at_least2_triggers_XRprime_R2_2','replace_excluded'],
  global_stop=['any task d_min<5mm','any task contact','nominal continuation after predicted<h'],new_flags_default_off=True,
  retention='All current required inputs and minimum originals through inline report; no cold relocation; persistent two-second storage upper.'))
 return p
def gazebo_gate(root,expected):
 p=enroll(root)
 if (p/'online_stop.json').exists():raise RuntimeError('Round21 global online stop')
 monitor=load(Path(root)/'outputs/storage_budget_20261202/live.json')
 if time.time_ns()-monitor['wall_ns']>6000000000:raise RuntimeError('Two-second storage observer is stale')
 if monitor['project_upper_bytes']>92000000000:raise RuntimeError('Pause starts: conservative observed upper above92GB')
 if not (p/'disk/upper_every_2s.jsonl').exists():raise RuntimeError('Persistent two-second journal missing')
 r=record(root,reserve=expected+10000000000,label='round21_task_reservation')
 if r['project_bytes']>92000000000:raise RuntimeError('Pause starts above92GB')
 f=p/'disk/first_gazebo_gate.json'
 if not f.exists():
  if r['project_bytes']>78000000000:raise RuntimeError('First Gazebo task requires<=78GB')
  immutable(f,r)
 return r
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();print(enroll(a.root))
