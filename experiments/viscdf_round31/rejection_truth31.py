"""Offline exact-ID rejection witnesses. Never imports or supplies an online plan."""
import argparse,collections,ctypes as ct,sys
import numpy as np
from common31 import *
from core_evidence30 import Core
TAGS={
 'c639g06023e1':6,'c639g19026e1':19,'c639g26028e1':26,
 'c639g39026e1':39,'c639avr023e1':6,'c639avrg023e1':6,
 'c641dg06023e1':6,'c641dg19026e1':19,'c641dg26028e1':26,
 'c641dg39026e1':39,'c641dgold015n1':None}
BASE=OUT/'P3/rejection_truth'
def register():
    value=dict(priority=['start_rejected','true_collision','voxel_inflation','learned_false_rejection','other'],
       exact_binding=['session','sequence','raw_candidate_stamp_ns','audited_trajectory_stamp_ns'],
       geometry='Actual Arm.urdf collision meshes; exact FCL near-field and conservative AABB free bounds. Positive collision witnesses use only known occupied GCDF pairs. Free proofs use all scene occupied cubes, a conservative superset of known occupancy. UNKNOWN VBC has its own explicit other cause.',
       zero_tolerance_m=1e-9,free_certificate='Every audited joint-linear interval has nonnegative Lipschitz lower bounds; inconclusive refinement is other, never false rejection.',
       physical_ground='Actual planar ground represented by a20m square box with top z=0, wider than all arm configurations.',
       limitation='True-collision and voxel-inflation node witnesses prove a cause. Free proofs cover the audited piecewise-linear geometry, not physical tracking error or online trajectory feasibility.',
       source_sha256=sha(__file__))
    target=BASE/'rules.json'
    if target.exists():assert json.loads(target.read_text())==value
    else:save(target,value)
    return value
class Truth:
    def __init__(self,boxes):
        from diagnostic_geometry30 import Geometry
        self.g=Geometry();self.m=self.g.mesh
        self.ids=np.flatnonzero(self.m.owners>0)
        self.handles=(ct.c_void_p*len(self.ids))(*(self.m.parts[j][2]for j in self.ids))
        self.owners=np.ascontiguousarray(self.m.owners[self.ids]);self.boxes=np.ascontiguousarray(boxes,float).reshape(-1,6)
        from diagnostic_geometry30 import merged_cubes
        grid_idx,_=self.g.cells(self.boxes[:-1],ground=True)
        self.all_scene_cubes=merged_cubes(grid_idx)
        self.cache={}
    def distances(self,q,boxes):
        q=np.ascontiguousarray(q,float);boxes=np.ascontiguousarray(boxes,float).reshape(-1,6);key=(q.tobytes(),boxes.tobytes())
        if key not in self.cache:
            d=np.empty(len(self.ids)*len(boxes));body=np.ascontiguousarray(self.m.body(q)[self.ids])
            n=self.m.lib.scene_constraints(self.handles,body,len(self.ids),self.owners,boxes,len(boxes),1,d)
            assert n==len(d);self.cache[key]=d.reshape(len(self.ids),len(boxes))
            if len(self.cache)>20000:self.cache.pop(next(iter(self.cache)))
        return self.cache[key]
    def free_curve(self,curve,boxes):
        boxes=np.ascontiguousarray(boxes,float).reshape(-1,6)
        if not len(boxes):return dict(proven=True,minimum_lower_bound_m=None,samples=0)
        levers=np.repeat(self.m.body_levers[self.ids],len(boxes),axis=0)
        samples={};bound=1e9;budget=[10000]
        def values(q):
            key=np.ascontiguousarray(q,float).tobytes()
            if key not in samples:samples[key]=self.distances(q,boxes).ravel()
            return samples[key]
        def rec(a,b,depth):
            nonlocal bound
            da,db=values(a),values(b)
            if min(da.min(),db.min())<=1e-9:return False
            lower=np.minimum(da,db)-levers@abs(b-a)/2
            if lower.min()>1e-9:bound=min(bound,float(lower.min()));return True
            if depth>=20 or budget[0]<=0:return False
            budget[0]-=1;mid=(a+b)/2
            return rec(a,mid,depth+1)and rec(mid,b,depth+1)
        passed=all(rec(a,b,0)for a,b in zip(curve[:-1],curve[1:]))
        return dict(proven=passed,minimum_lower_bound_m=bound if passed else None,samples=len(samples))
    def classify(self,batch):
        if batch.get('malformed'):return 'other',dict(reason='Native malformed batch rejection; no geometric attribution')
        q=np.asarray(batch['curve']['q'],float);steps=np.asarray(batch['original_timestep']);sources=np.asarray(batch['source_type']);xyz=np.asarray(batch['point_flat']).reshape(-1,3)
        ds=np.asarray(batch['distance']);bad=sorted(set(batch['occupied_violations'])|set(np.flatnonzero((sources==1)&(ds<float(batch['learned_threshold']))).tolist()))
        if not bad:return 'other',dict(reason='No native occupied predicate violation in exact bound batch')
        if any(steps[j]==0 for j in bad):return 'start_rejected',dict(indices=[j for j in bad if steps[j]==0],reason='Native final occupied guard rejects the audited start itself')
        # Full omniscient represented scene is a conservative superset of the
        # known occupied subset; use it ONLY for negative/free proofs.
        cubes=self.all_scene_cubes
        witness=[]
        for j in bad:
            cube=np.r_[xyz[j],[.05,.05,.05]][None];d=self.distances(q[int(steps[j])],cube)
            # Only physical boxes intersecting this known occupied cell can
            # witness its true geometry. This never blames an unseen obstacle.
            overlap=np.all(abs(self.boxes[:,:3]-xyz[j])<=self.boxes[:,3:]/2+.025+1e-9,axis=1)
            physical=self.distances(q[int(steps[j])],self.boxes[overlap])
            if physical.size and physical.min()<=1e-9:
                k=int(physical.argmin())//physical.shape[1]
                return 'true_collision',dict(pair_index=j,timestep=int(steps[j]),link=self.m.parts[self.ids[k]][0],physical_clearance_m=float(physical.min()),known_cell=xyz[j].tolist())
            if d.min()<=1e-9:witness.append(dict(pair_index=j,timestep=int(steps[j]),known_cell=xyz[j].tolist(),cube_clearance_m=float(d.min())))
        real=self.free_curve(q,self.boxes)
        if witness and real['proven']:return 'voxel_inflation',dict(cube_witness=witness[0],physical_free_certificate=real)
        represented=self.free_curve(q,cubes)if real['proven']else None
        if real['proven']and represented['proven']and not batch['occupied_violations']:
            return 'learned_false_rejection',dict(physical_free_certificate=real,all_scene_cubes_free_certificate=represented,learned_bad_indices=bad)
        return 'other',dict(reason='Primitive occupied bound conservatism or unresolved continuous free proof; not attributed to learning',physical_free_certificate=real,all_scene_cubes_free_certificate=represented,cube_collision_witnesses=witness[:1],native_occupied_bad_indices=batch['occupied_violations'])
def run(tag):
    register();scratch()
    if TAGS[tag]is None:
        import xml.etree.ElementTree as ET
        observer=json.loads((OUT/'windows'/tag/'world_observer.json').read_text())
        world=Path(observer['source_world']);boxes=[]
        for model in ET.parse(world).findall('.//world/model'):
            shape=model.find('link/collision/geometry/box/size')
            if shape is None:raise RuntimeError('Unsupported diagnostic world geometry')
            pose=np.fromstring(model.findtext('pose','0 0 0 0 0 0'),sep=' ')
            if np.any(abs(pose[3:])>1e-12):raise RuntimeError('Rotated world box needs explicit oracle')
            boxes.append([*pose[:3],*np.fromstring(shape.text,sep=' ')])
    else:
        scene=next(s for s in json.loads((R29/'GEN/final_manifest.json').read_text())['scenes']if s['index']==TAGS[tag])
        world=Path(scene['world_file']);assert sha(world)==scene['scene_sha256']
        boxes=[[*b['center_m'],*b['size_m']]for b in scene['obstacles']]
    boxes+=[[0,0,-.5,20,20,1]]
    truth=Truth(boxes);capture=ROOT/'.runtime_tmp'/tag/'baseline/fixed/runtime/outputs/cdf_model_ab'/(tag+'_rejections.jsonl')
    batches={}
    for line in capture.open():
        b=json.loads(line);assert hashlib.sha256(json.dumps(b['curve'],sort_keys=True,separators=(',',':')).encode()).hexdigest()==b['curve_sha256'];assert b['curve']['stamp_ns']==b['batch_stamp_ns'];d=b['diagnostic'];key=(str(d['transfer_key'][0]),str(d['transfer_key'][1]),str(d['raw_candidate_stamp_ns']),str(b['batch_stamp_ns']))
        assert key not in batches;batches[key]=b
    if tag.startswith('c639'):c=Core(tag)
    else:
        c=Core.__new__(Core);c.tag=tag
        from zipfile import ZipFile
        c.path=OUT/'paper_windows/round31'/(tag+'.zip');c.z=ZipFile(c.path)
    r=c.json('window/result.json');lo=r['clock']['arm_clock_ns'];hi=lo+60000000000;terminal={}
    for t,f,text in c.messages('native/candidate_admission_status.csv',lo,hi):
        if f.get('admission_stage')=='terminal':terminal[(f.get('session'),f.get('sequence'),f.get('raw_candidate_stamp_ns'))]=(t,f)
    rows=[]
    for key,(t,f)in terminal.items():
        if f.get('result')=='safe'or f.get('committed')=='1':continue
        identity=key+(f.get('audited_trajectory_stamp_ns'),);batch=batches.get(identity)
        if f.get('safety_gate')=='vbc':kind,evidence='other',dict(reason='UNKNOWN VBC native rejection',native_witness=json.loads(f['vbc_evidence']))
        elif batch is None:kind,evidence='other',dict(reason='No exact four-field identity-bound final batch',terminal=f)
        else:kind,evidence=truth.classify(batch)
        row=dict(evidence_id=tag+':'+':'.join(str(x)for x in identity),identity=list(identity),classification=kind,evidence=evidence,batch_curve_sha256=None if batch is None else batch['curve_sha256']);rows.append(row)
        append(BASE/(tag+'.progress.jsonl'),dict(completed=len(rows),classification=kind,wall_ns=time.time_ns()))
    summary=dict(tag=tag,rejections=len(rows),counts=dict(collections.Counter(r['classification']for r in rows)),capture_sha256=sha(capture),rules_sha256=sha(BASE/'rules.json'),world_file=str(world),world_sha256=sha(world),online_input=False)
    save(BASE/(tag+'.json'),dict(summary=summary,rows=rows));c.close();print('EXACT_REJECTION_TRUTH',tag,summary['counts'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('tag',nargs='?');p.add_argument('--register',action='store_true');a=p.parse_args();register()if a.register else run(a.tag)
