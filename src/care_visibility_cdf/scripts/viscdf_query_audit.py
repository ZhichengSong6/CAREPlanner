"""Lossless optional measurement stream; never a visibility decision source."""
import json
import os
from pathlib import Path
import threading
import time


def enabled():return os.environ.get('CARE_VISCDF_AUDIT_LOG','false')=='true'


class QueryAudit:
    def __init__(self):
        folder=Path(os.environ['CARE_VISCDF_AUDIT_DIR']);folder.mkdir(parents=True,exist_ok=True)
        self.stream=(folder/('queries_%d.jsonl'%os.getpid())).open('x',buffering=1)
        self.selected_stream=(folder/('selected_%d.jsonl'%os.getpid())).open('x',buffering=1)
        self.lock=threading.Lock();self.local=threading.local();self.sequence=0;self.selected_sequence=0;self.source='viscdf'
    @staticmethod
    def stamp():
        # No ROS dependency for offline inference or imports.
        try:
            import rospy
            if not rospy.rostime.is_rostime_initialized():return None
            return rospy.Time.now().to_nsec()
        except (ImportError,RuntimeError):return None
    def record(self,inputs,outputs,heads,began):
        # Detach copies only. Return tensor/autograd remain untouched.
        end=time.perf_counter_ns();x=inputs.detach().cpu().tolist();y=outputs.detach().cpu().tolist()
        with self.lock:
            self.sequence+=1
            self.local.last_record_sequence=self.sequence
            row=dict(pid=os.getpid(),source=self.source,sequence=self.sequence,ros_ns=self.stamp(),monotonic_ns=time.monotonic_ns(),
                head_ids=heads,inputs_p_then_q=x,outputs=y,model_ns=end-began,
                role=getattr(self.local,'role','planner_query'))
            self.stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
    def selected(self,full_model,token,region,q,points,sensor,joint_mask=None,analytical_filters=None):
        import torch
        anchor=next(full_model.parameters(),None)
        if anchor is None:anchor=next(full_model.buffers())
        device=anchor.device
        p=torch.as_tensor(points,dtype=torch.float32,device=device).reshape(-1,3)
        qq=torch.as_tensor(q,dtype=torch.float32,device=device).reshape(1,7).expand(len(p),7)
        self.local.role='selected_pose_measurement'
        try:
            with torch.no_grad():values=full_model(torch.cat((p,qq),dim=-1)).detach().cpu().tolist()
        finally:self.local.role='planner_query'
        def plain(value):
            import math
            if value is None or isinstance(value,(str,bool,int)):return value
            if isinstance(value,float):return value if math.isfinite(value) else None
            if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
            if isinstance(value,(list,tuple)):return [plain(v) for v in value]
            if hasattr(value,'tolist'):return plain(value.tolist())
            raise TypeError('Unsupported analytical audit field '+type(value).__name__)
        from viscdf_filter_audit import binding
        filter_binding=binding(analytical_filters, q, points, sensor, joint_mask)
        row=dict(pid=os.getpid(),measurement_query_sequence=self.local.last_record_sequence,source=self.source,schema=3,filter_binding=filter_binding,ros_ns=self.stamp(),monotonic_ns=time.monotonic_ns(),observation_token=token,
            region_token=region,q=list(map(float,q)),points=p.cpu().tolist(),heads=values,selected_sensor=int(sensor),
            q_vis_joint_mask=plain(joint_mask),analytical_filters=plain(analytical_filters))
        with self.lock:
            self.selected_sequence+=1;row['selected_sequence']=self.selected_sequence
            row['selection_event']='care_selection_audit_v1_%d_%d'%(os.getpid(),self.selected_sequence)
            self.selected_stream.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        return row['selection_event']


def attach(full_model):
    if enabled():
        full_model._query_audit=QueryAudit()
        full_model._query_audit.source=getattr(full_model,'_audit_value_source','viscdf')


def selected(full_model,token,region,q,points,sensor,joint_mask=None,analytical_filters=None):
    audit=getattr(full_model,'_query_audit',None)
    if audit is not None:return audit.selected(full_model,token,region,q,points,sensor,joint_mask,analytical_filters)
