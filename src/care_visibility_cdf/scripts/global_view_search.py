"""Diagnostic full-workspace observer proposals; all native safety gates stay active."""
import os,sys
from pathlib import Path
import numpy as np

def enabled():
 return os.getenv('CARE_GLOBAL_VIEW_SEARCH')=='true' and os.getenv('CARE_DIAGNOSTIC_RUN')=='true'

class GlobalViews:
 def __init__(self,node):
  helpers=Path(os.environ['CARE_GLOBAL_VIEW_HELPERS']).resolve();sys.path.insert(0,str(helpers))
  from round21_views import Search
  self.search=Search(Path(os.environ['CARE_GLOBAL_VIEW_ROOT']));self.node=node
 def predict(self,q,points,record):
  return self.search.predict(q,points,record[3].reshape(-1)==1)
 def proposal(self,q0,points,state_stamp=None):
  import rospy
  repair=getattr(self.node,'_lv2_repair',None);now=rospy.Time.now().to_sec();record=repair.snapshot(now) if repair is not None else None
  if record is None:raise ValueError('global_observer_fresh_map_unavailable')
  def allowed(q):return repair.memory.allowed(repair.memory.identity(q,points),now)
  answer=self.search.select(np.asarray(q0),points,record[3].reshape(-1)==1,allowed=allowed,max_trials=16)
  self.node._trace_observation('global_view_search',q_start=np.asarray(q0).tolist(),points=np.asarray(points).tolist(),map_stamp_s=record[0],measured_stamp_s=state_stamp,**answer)
  if answer['q'] is None:raise ValueError('global_observer_no_direct_certified_proposal')
  self.node._trace_observation('global_observer_selected',q=answer['q'],points=np.asarray(points).tolist(),map_stamp_s=record[0],reason=answer['proposal_reachability'])
  return dict(q_vis=answer['q'],q_zero=np.asarray(q0).tolist(),q_vis_joint_mask=[1.]*7,final_f_min=0.,shared_solution_mode='global_observer_direct_certified',per_sensor_hybrid_used=False,per_sensor_selected_sensor_id=-1,per_sensor_selected_sensor_frame='global_union',per_sensor_selected_rank=1,per_sensor_hybrid=dict(enabled=True,proposal_kind='full_workspace_mesh_observer',candidates=answer['tested'],stage_ms={}))
