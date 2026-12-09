"""Known blockers propose neighboring UNKNOWN observations; no motion authority."""
import itertools,json,math,os,threading
import numpy as np
from f1_decision_audit import record

def neighborhood(points,resolution=.05):
    # The first one-cell layer, fixed by the unchanged native map resolution.
    values={tuple(float(p[i])+resolution*d[i]for i in range(3))for p in points
            for d in itertools.product((-1,0,1),repeat=3)if any(d)}
    return sorted(values)

def unknown_points(points,reply,threshold):
    n=len(points)
    if not reply.valid or reply.clock_fault or abs(reply.resolution-.05)>1e-9:
        raise ValueError('Invalid native map snapshot')
    if any(len(getattr(reply,k))!=n for k in('inside_map','confidence_now','occupancy')):
        raise ValueError('Incomplete snapshot arrays')
    result=[]
    for p,inside,c,o in zip(points,reply.inside_map,reply.confidence_now,reply.occupancy):
        if not math.isfinite(c)or not math.isfinite(o):raise ValueError('Nonfinite snapshot')
        if inside and o<=.5 and c<threshold:result.append(p)
    return result

class ObstacleObservation:
    def __init__(self,node):
        import rospy
        from std_msgs.msg import String
        from care_confidence_map.srv import QueryConfidenceSnapshot
        self.node=node;self.lock=threading.Lock();self.pending=None;self.handled=set()
        self.query=rospy.ServiceProxy(node.confidence_query_service+'_snapshot',QueryConfidenceSnapshot,persistent=False)
        self.sub=rospy.Subscriber('/care_planner/f1/known_obstacle_advisory',String,self.receive,queue_size=1)
    def receive(self,msg):
        try:
            data=json.loads(msg.data)
            stamp=int(data['audited_stamp_ns']);raw=int(data['raw_stamp_ns']);seq=int(data['sequence'])
            xyz=np.asarray(data['known_points'],float).reshape(-1,3)
            if stamp<=0 or raw<=0 or seq<=0 or not len(xyz)or not np.isfinite(xyz).all():raise ValueError('Invalid advisory')
            data['known_points']=xyz.tolist()
            with self.lock:
                if stamp not in self.handled:self.pending=data
        except (ValueError,KeyError,TypeError)as exc:record('known_advisory_invalid',error=str(exc))
    def process(self):
        import rospy
        from geometry_msgs.msg import Point
        from care_confidence_map.srv import QueryConfidenceSnapshotRequest
        from std_msgs.msg import Float64MultiArray
        with self.lock:event=self.pending
        if event is None:return
        stamp=int(event['audited_stamp_ns']);key=(stamp//1000000000,stamp%1000000000)
        with self.node._gcdf_recovery_lock:cached=self.node._gcdf_recovery_trajectory_cache.get(key)
        if cached is None:return
        points=neighborhood(event['known_points'])
        request=QueryConfidenceSnapshotRequest();request.horizon_s=0.;request.minimum_confidence=float(self.node.seen_threshold)
        request.points=[Point(*p)for p in points]
        try:
            reply=self.query(request);targets=unknown_points(points,reply,request.minimum_confidence)
        except Exception as exc:
            record('known_advisory_snapshot_failed',identity=event,error=str(exc));return
        binding=dict(instance=reply.instance,epoch=int(reply.epoch),revision=int(reply.revision),
            snapshot_ns=reply.snapshot_stamp.to_nsec(),map_update_ns=reply.map_update_stamp.to_nsec())
        record('known_advisory_snapshot',identity=event,map=binding,points=points,
            inside=list(reply.inside_map),confidence=list(reply.confidence_now),occupancy=list(reply.occupancy),unknown_targets=targets)
        # All eligible neighbors are retained. Existing region clustering and
        # original per-sensor search/filter/budgets decide the actual view.
        if targets:
            payload=[event['sequence'],key[0],key[1],event['sweep_s'],event['timestep'],len(targets)]
            payload.extend(v for p in targets for v in p)
            admitted=self.node._gcdf_recovery_event_cb(Float64MultiArray(data=payload),
                f1_advisory=True,f1_map_context=binding)
            if admitted:
                self.node._process_gcdf_recovery_event()
            with self.node._gcdf_recovery_lock:
                processed=key in self.node._processed_gcdf_recovery_stamps
            if not processed:
                # Native UNKNOWN work takes priority; retry this advisory later.
                record('known_advisory_deferred',identity=event,map=binding,native_UNKNOWN_priority=True)
                return
        with self.lock:
            self.handled.add(stamp)
            if self.pending is event:self.pending=None
            if len(self.handled)>1024:self.handled.remove(min(self.handled))
        record('known_advisory_processed',identity=event,map=binding,unknown_count=len(targets),motion_authorized=False)

def attach(node):
    if os.environ.get('CARE_F1_OBSTACLE_OBSERVATION','false')=='true':return ObstacleObservation(node)
    return None
