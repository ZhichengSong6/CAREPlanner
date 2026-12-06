"""Read-only frozen selection snapshot and original map query law."""
import struct,sys
from types import SimpleNamespace
import numpy as np
from round25_common import *
sys.path.extend([str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612'),str(ROOT/'.worktrees/online-planner-612/scripts')])

class Stamp:
    def __init__(self,ns):self.ns=int(ns)
    def to_nsec(self):return self.ns
    def to_sec(self):return self.ns/1e9

class FrozenMap:
    def __init__(self,row):
        from snapshot_decoder import backing,blob,native_state
        folder=Path(row['snapshot_folder']);container,index=backing(folder/'float_map');entry=next(r for r in map(json.loads,Path(index).read_text().splitlines())if r['sha256']==row['snapshot_sha256'])
        self.payload=blob(container,entry['offset'],entry['sha256']);self.row=row;self.ns=int(row['actual_query_sim_ns']);self.revision=int(row['map_receipt']['receipt']['revision'])
        self.states=native_state(self.payload,self.ns)
        def field(kind,offset):return np.ndarray((33212,),kind,buffer=self.payload,offset=57+offset,strides=(135,))
        self.occupancy=field('<f4',28);seen=field('<f8',32);self.centers=np.column_stack(np.unravel_index(np.arange(33212),(38,38,23)))*.05+[-.95,-.95,0.]
        decay=struct.unpack_from('<d',self.payload,48)[0];age=self.ns/1e9-seen
        sensor=np.where((seen>=0)&(age>=0),np.exp(-np.maximum(age,0)/decay),0.)
        self.confidence=np.maximum(sensor,np.maximum(field('<f4',16)if self.payload[56]else 0.,field('<f4',20)))
        # The original point-cloud LOS callback consumes stored float32 xyz;
        # keep those coordinates rather than substituting idealized doubles.
        stored_xyz=np.column_stack([field('<f4',k)for k in(0,4,8)]).astype(float)
        self.occupied=stored_xyz[self.occupancy>.5]
        self.unknown=self.centers[self.states==0]
    def response(self,points):
        p=np.asarray(points,float).reshape(-1,3);scaled=(p-[-.95,-.95,0.])/.05
        # Native llround is half-away-from-zero, unlike numpy's ties-to-even.
        ijk=np.copysign(np.floor(abs(scaled)+.5),scaled).astype(np.int64)
        inside=np.all((p>=[-.95,-.95,0.])&(p<=[.95,.95,1.15])&(ijk>=0)&(ijk<[38,38,23]),axis=1)
        confidence=np.zeros(len(p));occupancy=np.zeros(len(p));ids=np.ravel_multi_index(tuple(ijk[inside].T),(38,38,23))
        confidence[inside]=self.confidence[ids];occupancy[inside]=self.occupancy[ids]
        return SimpleNamespace(valid=True,clock_fault=False,frame='base_link',instance=self.row['snapshot_key'],epoch=0,revision=self.revision,
            snapshot_stamp=Stamp(self.ns),resolution=.05,inside_map=inside,confidence_now=confidence,occupancy=occupancy)
    def external(self,runtime,points,q,sensor_id):
        from occupied_occlusion import first_blocker
        from validate_visibility_oracle import fk_transform,DEFAULT_JOINT_NAMES
        tf=fk_transform(runtime.sensor_chains[int(sensor_id)],dict(zip(DEFAULT_JOINT_NAMES,q)))
        hits=[dict(point=np.asarray(p).tolist(),**hit)for p in np.asarray(points).reshape(-1,3)for hit in[first_blocker(tf[:3,3],p,self.occupied)]if hit is not None]
        return dict(available=True,blocked=bool(hits),map_stamp_s=self.ns/1e9,sensor_id=int(sensor_id),sensor_origin=tf[:3,3].tolist(),hits=hits,
            source='Frozen actual-consumption snapshot occupancy, same original first_blocker; no actual-scene truth')
