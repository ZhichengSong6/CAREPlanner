"""Diagnostic observer proposals via an isolated read-only geometry worker."""
import base64,hashlib,json,os,select,subprocess,threading
from pathlib import Path
import numpy as np

def enabled():
 return os.getenv('CARE_GLOBAL_VIEW_SEARCH')=='true' and os.getenv('CARE_DIAGNOSTIC_RUN')=='true'

class GlobalViews:
 def __init__(self,node):
  self.node=node;self.lock=threading.RLock();self.sequence=0
  root=Path(os.environ['CARE_GLOBAL_VIEW_ROOT']);helpers=Path(os.environ['CARE_GLOBAL_VIEW_HELPERS']).resolve()
  folder=root/'outputs/r1_unknown_task_lookahead_20261117/task_sweep_handoff/612_round21';library=folder/'views/library.npz'
  with np.load(library) as data:self.q=data['q'].copy()
  expected=json.loads(library.with_suffix('.json').read_text())['sha256']
  if hashlib.sha256(library.read_bytes()).hexdigest()!=expected:raise ValueError('Observer library identity differs')
  tag=os.environ.get('CARE_ROUND18_TAG','offline');log=folder/'views/runtime'/(tag+'.stderr.log');log.parent.mkdir(parents=True,exist_ok=True);self.log=log.open('w')
  env=dict(os.environ)
  for key in ('PYTHONHOME','LD_PRELOAD'):env.pop(key,None)
  for key in ('PYTHONPATH','LD_LIBRARY_PATH','PKG_CONFIG_PATH'):
   env[key]=':'.join(x for x in env.get(key,'').split(':') if x and '/miniconda3/' not in x and '/python3.10/' not in x)
  env['PYTHONPATH']=str(helpers)+':'+env.get('PYTHONPATH','')
  self.process=subprocess.Popen(['/usr/bin/python3','-B',str(helpers/'round21_view_worker.py'),str(root)],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=self.log,text=True,bufsize=1,env=env)
  ready=self._read(90.)
  if not ready.get('ready'):raise RuntimeError('Observer oracle did not become ready')
 def _read(self,timeout):
  if not select.select([self.process.stdout],[],[],timeout)[0]:
   self.process.terminate();raise RuntimeError('Read-only observer timed out; no proposal issued')
  line=self.process.stdout.readline()
  if not line:raise RuntimeError('Read-only observer exited; no proposal issued')
  return json.loads(line)
 def request(self,action,q,points,known,blocked_q=None):
  with self.lock:
   self.sequence+=1;seq=self.sequence
   packet=dict(seq=seq,action=action,q=np.asarray(q).tolist(),points=np.asarray(points).tolist(),known=base64.b64encode(np.packbits(known,bitorder='little').tobytes()).decode(),blocked_q=blocked_q or [])
   self.process.stdin.write(json.dumps(packet,separators=(',',':'))+'\n');self.process.stdin.flush();result=self._read(8.)
   if result.get('seq')!=seq or 'error' in result:raise RuntimeError('Read-only observer failed: '+str(result))
   return result['answer']
 def predict(self,q,points,record):
  return self.request('predict',q,points,record[3].reshape(-1)==1)
 def proposal(self,q0,points,state_stamp=None):
  import rospy
  repair=getattr(self.node,'_lv2_repair',None);now=rospy.Time.now().to_sec();record=repair.snapshot(now) if repair is not None else None
  if record is None:raise ValueError('global_observer_fresh_map_unavailable')
  blocked=[q.tolist() for q in self.q if not repair.memory.allowed(repair.memory.identity(q,points),now)]
  answer=self.request('select',q0,points,record[3].reshape(-1)==1,blocked)
  identity=hashlib.sha256(record[3].tobytes()).hexdigest()
  self.node._trace_observation('global_view_search',q_start=np.asarray(q0).tolist(),points=np.asarray(points).tolist(),map_stamp_s=record[0],map_state_sha256=identity,measured_stamp_s=state_stamp,**answer)
  if answer['q'] is None:raise ValueError('global_observer_no_direct_certified_proposal')
  self.node._trace_observation('global_observer_selected',q=answer['q'],points=np.asarray(points).tolist(),map_stamp_s=record[0],map_state_sha256=identity,reason=answer['proposal_reachability'])
  return dict(q_vis=answer['q'],q_zero=np.asarray(q0).tolist(),q_vis_joint_mask=[1.]*7,final_f_min=0.,shared_solution_mode='global_observer_direct_certified',per_sensor_hybrid_used=False,per_sensor_selected_sensor_id=-1,per_sensor_selected_sensor_frame='global_union',per_sensor_selected_rank=1,per_sensor_hybrid=dict(enabled=True,proposal_kind='full_workspace_mesh_observer',candidates=answer['tested'],stage_ms={}))
