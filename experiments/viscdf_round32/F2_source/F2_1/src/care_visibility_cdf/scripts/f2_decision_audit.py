"""Optional F2 request/result and exact model-query binding; no decision outputs."""
import functools,json,math,os,threading,time,uuid
from pathlib import Path
_local=threading.local()
_lock=threading.Lock()
def enabled():return os.environ.get('CARE_F2_DECISION_AUDIT','false')=='true'
def context():return getattr(_local,'search',None)
def plain(value):
    if value is None or isinstance(value,(str,bool,int)):return value
    if isinstance(value,float):return value if math.isfinite(value) else None
    if isinstance(value,dict):return {str(k):plain(v)for k,v in value.items()if not callable(v)}
    if isinstance(value,(tuple,list)):return [plain(v)for v in value]
    if hasattr(value,'tolist'):return plain(value.tolist())
    return str(type(value).__name__)
def record(kind,**fields):
    if not enabled():return
    row=dict(kind=kind,pid=os.getpid(),wall_ns=time.time_ns(),monotonic_ns=time.monotonic_ns(),**plain(fields))
    folder=Path(os.environ['CARE_VISCDF_AUDIT_DIR']);folder.mkdir(parents=True,exist_ok=True)
    with _lock:
        with(folder/('f2_decisions_%d.jsonl'%os.getpid())).open('a')as f:f.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
def decision(function):
    @functools.wraps(function)
    def wrapped(self,region,trajectory,sweep_time_s,trajectory_received,trajectory_source):
        if not enabled():return function(self,region,trajectory,sweep_time_s,trajectory_received,trajectory_source)
        previous=context();identity=uuid.uuid4().hex;start=time.perf_counter_ns()
        map_context=region.get('f2_map_context')
        _local.search=dict(search_id=identity,source_trajectory_stamp_ns=trajectory.header.stamp.to_nsec(),
            trajectory_source=str(trajectory_source),map=map_context,
            map_binding_kind='coherent_UNKNOWN_snapshot'if map_context else'source_trajectory_identity_only_not_unique_consumed_map')
        record('search_entry_not_original_queue_request',**_local.search,points=region['points'],measured_q=self._latest_measured_q)
        try:
            result=function(self,region,trajectory,sweep_time_s,trajectory_received,trajectory_source)
            record('selection_result',**_local.search,elapsed_ns=time.perf_counter_ns()-start,result=result)
            return result
        except Exception as exc:
            record('selection_failure',**_local.search,elapsed_ns=time.perf_counter_ns()-start,error=str(exc));raise
        finally:_local.search=previous
    return wrapped
def candidates(function):
    @functools.wraps(function)
    def wrapped(*args,**kwargs):
        if not enabled():return function(*args,**kwargs)
        start=time.perf_counter_ns();parent=context()
        try:
            result=function(*args,**kwargs)
            record('candidate_pool',search=parent,elapsed_ns=time.perf_counter_ns()-start,points=args[1]if len(args)>1 else kwargs.get('points_xyz'),result=result)
            return result
        except Exception as exc:
            record('candidate_pool_failure',search=parent,elapsed_ns=time.perf_counter_ns()-start,error=str(exc));raise
    return wrapped
