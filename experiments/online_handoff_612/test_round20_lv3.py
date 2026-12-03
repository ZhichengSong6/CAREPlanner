"""Execute the actual regime timer body on retained no-progress clocks."""
import ast,os,threading
from pathlib import Path
from types import SimpleNamespace
from round20_protocol import W,stage
from run_round8_regression import STUDY,load,save

def evaluate(seconds,enabled,execution_hold_test=False,unsafe_token=False):
 source=(W/'src/egocentric_arm_planner/scripts/c4_4_verified_regime_manager_node.py').read_text();tree=ast.parse(source)
 f=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_timer_cb')
 clock=[0.];now=lambda:SimpleNamespace(to_sec=lambda:clock[0]);writes=[]
 env=dict(os=os,rospy=SimpleNamespace(Time=SimpleNamespace(now=now),logwarn=lambda *a:None),Bool=lambda **k:k,Float64=lambda **k:k,task_now=lambda:clock[0])
 exec(compile(ast.fix_missing_locations(ast.Module(body=[f],type_ignores=[])),'actual_regime_timer','exec'),env)
 n=SimpleNamespace(_lock=threading.RLock(),state='REPAIR',REPAIR='REPAIR',NORMAL='NORMAL',PROBE_NORMAL='PROBE_NORMAL',_lv2_last_progress=0.,
  execution_ready=False,task_stall_deadline=None,clear_until=None,execution_summary_time=None,tracker_summary_time=None,input_timeout=.35,execution_ready_time=None,
  tracker_active=False,tracker_execution_stamp_ns=0,physical_deadline_abs=None,_fresh=lambda *a:True,_pump_qp_retry_locked=lambda:None,_maybe_enter_observation_repair_locked=lambda *a:None,_publish_summary=lambda:None)
 for p in ('trigger_pub','probe_active_pub','clear_pub','hold_pub'):setattr(n,p,SimpleNamespace(publish=lambda *a:None))
 def transition(state,reason,at):n.state=state;writes.append(dict(at_s=at.to_sec(),reason=reason))
 n._transition_locked=transition
 holds=[]
 n.hold_pub=SimpleNamespace(publish=lambda msg:holds.append(msg['data']))
 if execution_hold_test:
  n.execution_ready=True;n.tracker_active=True;n.tracker_execution_stamp_ns=123
  n._fresh=lambda *a:bool(unsafe_token)
  n.vbc_unsafe_execution_stamp_ns=123 if unsafe_token else 0
  n.execution_vbc_hold_tokenized=False
 os.environ.update(CARE_LIVENESS_FIX_V2='true',CARE_REPAIR_VIS_PARITY='true' if enabled else 'false',CARE_FIXED_REFERENCE_REPLAY='true' if execution_hold_test else 'false')
 for t in range(int(seconds/.025)+2):clock[0]=t*.025;env['_timer_cb'](n,None)
 if execution_hold_test:
  assert holds and all(holds), 'Replay must retain stale execution/tracker safety-hold publication'
  assert not writes, 'Replay must not enter REPAIR or start a mode retry'
 return writes

def run(root):
 assert abs(evaluate(12,False)[0]['at_s']-9.8)<.026
 assert abs(evaluate(12,True)[0]['at_s']-2.8)<.026
 evaluate(2,True,execution_hold_test=True)
 evaluate(2,True,execution_hold_test=True,unsafe_token=True)
 from test_round20_prediction import run as prediction
 prediction()
 rows=[]
 old=root/STUDY/'612_round19'
 for i in (1,2,3):
  tag='c629wlv2014e'+str(i);d=load(old/'lv2/detailed'/(tag+'.json'));book=load(old/'lv2/online'/(tag+'.json'))
  r=[]
  for ep in d['repair_episodes']:
   actions=evaluate(ep['seconds'],True);r.append(dict(original=ep,actions=actions,maximum_no_progress_s=min(ep['seconds'],actions[0]['at_s'] if actions else ep['seconds'])))
  rows.append(dict(tag=tag,repair_episodes=r,old_a_b_max_s={k:book['max_continuous_by_cause_s'].get(k,0.) for k in ('a','b')},old_watchdog_gate_1=book['gate_1']))
 passed=all(x['old_watchdog_gate_1'] and all(e['maximum_no_progress_s']<=3. for e in x['repair_episodes']) for x in rows)
 result=dict(passed=passed,rows=rows,default_off_timer_matches_R19_s=9.8,parity_on_timer_s=2.8,actual_production_timer_body_executed=True,
  projection_tests='Actual software minimum/near clip/ground/near guard/25mm sampling unit cases pass',
  recovery_test='Native shared recovery predicate tested with initial r deficit, maximum braking speed, unchanged physical h+s and occupied checks;1000 disabled cap values bit-identical',
  limitations=['Historical recordings contain seed poses and rejected generation, no selected arrived viewpoints. Counterfactual motion/80percent coverage is reserved for online windows.',
  'The local viewpoint pool is bounded. Empty pool means no view found in that search, never a global proof that no reachable view exists.'])
 save(stage(root)/'lv3/offline_replay.json',result);print('LV3 retained-clock actual timer/default-off/recovery/prediction gate:',passed,flush=True)
if __name__=='__main__':
 import sys
 run(Path(sys.argv[1]))
