"""Optional F2 request/result and exact model-query binding; no decision outputs."""
import functools,json,math,os,threading,time,uuid,hashlib,io
from contextlib import contextmanager
from collections import OrderedDict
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
    folder=Path(os.environ['CARE_VISCDF_AUDIT_DIR'])
    try:
        folder.mkdir(parents=True,exist_ok=True)
        with _lock:
            with(folder/('f2_decisions_%d.jsonl'%os.getpid())).open('a')as f:f.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n')
    except (OSError,ValueError,TypeError) as exc:
        _local.audit_error=str(exc) # diagnostic failure cannot alter an algorithm result

def decision(function):
    @functools.wraps(function)
    def wrapped(self,region,trajectory,sweep_time_s,trajectory_received,trajectory_source):
        if not enabled():return function(self,region,trajectory,sweep_time_s,trajectory_received,trajectory_source)
        previous=context();identity=uuid.uuid4().hex;start=time.perf_counter_ns()
        map_context=region_map(region)
        origin=getattr(_local,'origin',None)
        _local.search=dict(search_id=identity,source_trajectory_stamp_ns=trajectory.header.stamp.to_nsec(),
            trajectory_source=str(trajectory_source),map=map_context,origin=origin,
            map_binding_kind='exact_consumed_region_query'if map_context else'source_trajectory_identity_only_not_unique_consumed_map')
        record('selection_search_started',**_local.search,points=region['points'],measured_q=self._latest_measured_q)
        try:
            result=function(self,region,trajectory,sweep_time_s,trajectory_received,trajectory_source)
            record('selection_result',**_local.search,elapsed_ns=time.perf_counter_ns()-start,request_to_result_ns=None if origin is None else time.monotonic_ns()-origin['received_monotonic_ns'],result=result)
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

# These dictionaries are audit-only. Original queue records and messages are
# never annotated or replaced, and object identity prevents nearest matching.
_queue=OrderedDict()
_queue_lock=threading.Lock()

def points_key(ob):
    return tuple(tuple(float(x)for x in p)for p in ob['points'])

def compact_context():
    c=context()
    if c is None:return None
    return dict(search_id=c['search_id'],queue_request_id=(c.get('origin')or{}).get('queue_request_id'),
                region_map_query_id=(c.get('map')or{}).get('query_id'),
                source_trajectory_stamp_ns=c['source_trajectory_stamp_ns'])

def capture_bundle(function):
    @functools.wraps(function)
    def wrapped(self,msg,urgent_recovery=False):
        if not enabled():return function(self,msg,urgent_recovery=urgent_recovery)
        previous=getattr(_local,'incoming',None)
        _local.incoming=dict(received_monotonic_ns=time.monotonic_ns(),received_wall_ns=time.time_ns(),
            topic=getattr(self,'execution_active_set_bundle_topic',None)if urgent_recovery else getattr(self,'active_set_bundle_topic',None))
        try:
            wire=io.BytesIO();msg.serialize(wire)
            _local.incoming['message_sha256']=hashlib.sha256(wire.getvalue()).hexdigest()
        except Exception:
            _local.incoming['message_sha256']=None
        try:return function(self,msg,urgent_recovery=urgent_recovery)
        finally:_local.incoming=previous
    return wrapped

def capture_enqueue(function):
    @functools.wraps(function)
    def wrapped(self,*args,**kwargs):
        if not enabled():return function(self,*args,**kwargs)
        try:item=args[0]if args else kwargs[function.__code__.co_varnames[1]]
        except (KeyError,IndexError):return function(self,*args,**kwargs)
        incoming=getattr(_local,'incoming',None)or dict(received_monotonic_ns=time.monotonic_ns(),received_wall_ns=time.time_ns(),topic=None)
        receipt=dict(incoming,queue_request_id=uuid.uuid4().hex,source=item['source'],
            identity=plain(item.get('identity')),generation=item.get('generation'),points=plain(item['points']))
        result=function(self,*args,**kwargs)
        record('queue_request_'+str(result),**receipt)
        if result=='enqueued':
            with _queue_lock:
                _queue[id(item)]=(item,receipt)
                while len(_queue)>256:_queue.popitem(last=False)
        return result
    return wrapped

@contextmanager
def origin(work):
    if not enabled():yield;return
    previous=getattr(_local,'origin',None)
    with _queue_lock:
        found=_queue.get(id(work))
        _local.origin=found[1]if found is not None and found[0]is work else None
    try:yield
    finally:_local.origin=previous

def _map_result(ob,request,response):
    if not enabled():return
    received_wall_ns=time.time_ns()
    request_bytes=io.BytesIO();response_bytes=io.BytesIO()
    request.serialize(request_bytes);response.serialize(response_bytes)
    stamp=getattr(response,'evidence_stamp',None)
    evidence=dict(query_id=uuid.uuid4().hex,instance=getattr(response,'evidence_instance',None),
        revision=getattr(response,'evidence_revision',None),
        map_stamp_ns=None if stamp is None else str(stamp.to_nsec()),
        request_sha256=hashlib.sha256(request_bytes.getvalue()).hexdigest(),
        response_sha256=hashlib.sha256(response_bytes.getvalue()).hexdigest(),points=plain(ob['points']),
        consumed_by='original_query_region_seen',received_wall_ns=received_wall_ns,received_monotonic_ns=time.monotonic_ns())
    cache=getattr(_local,'region_maps',None)
    if cache is None:cache=OrderedDict();_local.region_maps=cache
    cache[id(ob)]=(ob,points_key(ob),evidence)
    while len(cache)>256:cache.popitem(last=False)
    record('region_map_query_consumed',**evidence)

def region_map(ob):
    cache=getattr(_local,'region_maps',{})
    item=cache.get(id(ob))
    return item[2]if item is not None and item[0]is ob and item[1]==points_key(ob)else None

def map_result(ob,request,response):
    try:return _map_result(ob,request,response)
    except Exception as exc:
        record('map_audit_error',error=str(exc))
        return None
