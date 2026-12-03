"""Proposal-only REPAIR liveness. All trajectories retain the full safety audits."""
import os
import threading
from types import SimpleNamespace
import numpy as np


def enabled():
    return os.getenv('CARE_LIVENESS_FIX_V2') == 'true'


class ViewMemory:
    def __init__(self):
        self.blocked = {}
        self.key = None
        self.arrival = None
        self.seen = set()

    @staticmethod
    def identity(q, points):
        return tuple(np.rint(np.asarray(q)*1000).astype(int))

    def allowed(self, key, now):
        return now >= self.blocked.get(key, -1.)

    def prime(self, key, known):
        # Newly assigned obligation cells that were already FREE are not progress.
        if key != self.key:
            self.key, self.arrival, self.seen = key, None, set(known)
        else:self.seen.update(known)

    def reached(self, key, now, known, at_target):
        known = set(known)
        if key != self.key:
            self.key, self.arrival, self.seen = key, None, known
        if known-self.seen:
            self.arrival = now
            self.seen.update(known)
            return 'progress'
        if not at_target:
            self.arrival = None
            return None
        if self.arrival is None:
            self.arrival = now
        if now-self.arrival >= 1.8:
            self.blocked[key] = now+10.
            self.arrival = None
            return 'stalled'
        return None


class RepairRuntime:
    def __init__(self, node):
        import rospy
        from sensor_msgs.msg import PointCloud2
        from std_msgs.msg import String
        self.node, self.lock = node, threading.RLock()
        self.map = None
        self.memory = ViewMemory()
        self.target = None
        self.validation_emitted=set()
        self.progress = rospy.Publisher('/care_planner/lv2/repair_progress', String, queue_size=8)
        self.sub = rospy.Subscriber('/care_planner/confidence_map/tracking_evidence', PointCloud2,
                                    self.grid, queue_size=1)
        self.timer = rospy.Timer(rospy.Duration(.1), self.tick)

    def grid(self, msg):
        try:
            field = next(f for f in msg.fields if f.name == 'state')
            meta = np.ndarray((msg.height,msg.width,4), dtype='<f8', buffer=msg.data,
                              strides=(msg.row_step,msg.point_step,8))
            states = np.ndarray((msg.height,msg.width,field.count), dtype='u1', buffer=msg.data,
                               offset=field.offset, strides=(msg.row_step,msg.point_step,1)).copy()
            with self.lock:
                self.map = (msg.header.stamp.to_sec(), meta[0,0,:3].copy(), float(meta[0,0,3]), states)
        except (ValueError, StopIteration, TypeError):
            with self.lock:self.map = None

    def snapshot(self, now):
        with self.lock:record = self.map
        if record is None or not 0 <= now-record[0] <= .1:
            return None
        return record

    @staticmethod
    def indices(record, xyz):
        """Native cell IDs from this actual map, without offline bag readers."""
        ids=np.floor((np.atleast_2d(xyz)-record[1])/record[2]+.5).astype(np.int64)
        shape=np.asarray(record[3].shape)
        ids=ids[np.all((ids>=0)&(ids<shape),axis=1)]
        return (ids[:,0]*shape[1]+ids[:,1])*shape[2]+ids[:,2]

    @staticmethod
    def free(record, xyz):
        xyz = np.atleast_2d(xyz)
        ids = np.floor((xyz-record[1])/record[2]+.5).astype(int)
        valid = np.all((ids >= 0)&(ids < np.asarray(record[3].shape)), axis=1)
        result = np.zeros(len(ids), bool)
        ii = ids[valid]
        result[valid] = record[3][ii[:,0],ii[:,1],ii[:,2]] == 1
        return result

    def proposal(self, q, points):
        import rospy
        from ray_prediction import predict
        now = rospy.Time.now().to_sec()
        points = np.asarray(points).reshape(-1,3)
        key = self.memory.identity(q, points)
        if not self.memory.allowed(key,now):
            return dict(accepted=False,reason='view_blacklisted_10s',candidate_count=1)
        runtime = getattr(self.node,'_per_sensor_runtime',None)
        record = self.snapshot(now)
        if runtime is None or record is None:
            return dict(accepted=False,reason='prediction_snapshot_unavailable',candidate_count=1)
        global_observer=getattr(self.node,'_global_observer',None)
        if global_observer is not None:
            hits=global_observer.predict(np.asarray(q),points,record)
            result=dict(accepted=bool(hits),reason='mesh_global_predicted_obligation_write' if hits else 'mesh_global_no_observable_obligation',observable_ids=hits,candidate_count=1,map_stamp_s=record[0])
            self.node._trace_observation('global_observer_final_prediction',q=np.asarray(q).tolist(),points=points.tolist(),**result)
            return result
        ids = np.argwhere(record[3] == 2)
        occupied = record[1]+record[2]*ids
        model = SimpleNamespace(primitives=runtime.primitives,chains=runtime.collision_chains,
                                sensors=runtime.sensor_chains)
        # The existing shared predictor enforces native 25 mm samples and the
        # target-cell 25 mm chord. G1 additionally checks the raw-origin near point.
        result = predict(model,np.asarray(q),points,occupied,no_return_free=True,
                         grid_indices=lambda xyz:self.indices(record,xyz),
                         near_free=(lambda xyz:self.free(record,xyz)) if os.getenv('CARE_TOF_NEAR_GUARD')=='true' else None)
        hits = [] if result is None else result.get('observable_ids',result.get('finite_ids',[]))
        proposal=dict(accepted=bool(hits),reason='predicted_obligation_write' if hits else 'bounded_pool_no_observable_obligation',
                    observable_ids=hits,candidate_count=1,prediction=result,map_stamp_s=record[0])
        if os.getenv('CARE_REPAIR_VIS_PARITY')=='true':
            self.node._trace_observation('lv3_view_prediction',q=np.asarray(q).tolist(),points=points.tolist(),**proposal)
        return proposal

    def publication(self, ob, target):
        import rospy
        points=np.asarray(ob['points']).copy();key=self.memory.identity(target['q_vis'],points)
        record=self.snapshot(rospy.Time.now().to_sec())
        with self.lock:
            previous=self.target
            old=set() if previous is None else {tuple(p) for p in np.rint(previous['points']*10000).astype(int)}
            fresh=[tuple(p) for p in np.rint(points[self.free(record,points)]*10000).astype(int)] if record is not None else []
            # For an unchanged view, baseline only newly assigned points. A
            # genuine FREE transition of the existing obligation still counts.
            baseline=fresh if key!=self.memory.key else [p for p in fresh if p not in old]
            self.memory.prime(key,baseline)
            self.target = dict(target,points=points,baseline_unavailable=record is None,assigned_s=rospy.Time.now().to_sec(),
                arrival_s=None,predicted_cell_keys={tuple(p) for p in np.rint(points*10000).astype(int)}-set(baseline))
            if os.getenv('CARE_REPAIR_VIS_PARITY')=='true':
                self.node._trace_observation('lv3_view_assigned',q=target['q_vis'],points=points.tolist(),
                    observation_token=target['observation_token'],already_free=baseline)

    def tick(self, _event):
        import rospy
        from std_msgs.msg import String
        with self.lock:target = self.target
        state = getattr(self.node,'_latest_measured_q',None)
        if target is None or state is None:return
        now=rospy.Time.now().to_sec();record=self.snapshot(now)
        if record is None:return
        points=target['points'];key=self.memory.identity(target['q_vis'],points)
        free=[tuple(p) for p in np.rint(points[self.free(record,points)]*10000).astype(int)]
        mask=np.asarray(target['q_vis_joint_mask'])
        at_target=np.max(abs((np.asarray(state)-target['q_vis'])*mask)) <= .01
        with self.lock:
            if self.target is not target:return
            if target.get('baseline_unavailable'):
                self.memory.prime(key,free);target['baseline_unavailable']=False
                return
            if at_target and target['arrival_s'] is None:target['arrival_s']=now
            result=self.memory.reached(key,now,free,at_target)
            token=target['observation_token']
            if (os.getenv('CARE_REPAIR_VIS_PARITY')=='true' and target['arrival_s'] is not None and
                    now-target['arrival_s']>=1.8 and token not in self.validation_emitted):
                self.validation_emitted.add(token)
                newly=target['predicted_cell_keys'].intersection(free)
                self.node._trace_observation('lv3_view_validation',observation_token=token,
                    predicted=len(target['predicted_cell_keys']),actual_new_free=len(newly),
                    arrival_s=target['arrival_s'],checked_s=now,points=points.tolist(),
                    map_stamp_s=record[0],scope='Actual FREE transitions, excludes assignment-time already-FREE baseline')
        if result=='progress':
            self.progress.publish(String(data='new_free='+str(len(free))))
        elif result=='stalled':
            self.node._trace_observation('lv2_view_no_new_free',observation_token=target['observation_token'],
                                         blacklist_s=10.,at_target_s=1.8,points=points.tolist())
            callback=getattr(self.node,'_stalled_view_cb',None)
            if callback is not None:callback(String(data=target['observation_token']))
