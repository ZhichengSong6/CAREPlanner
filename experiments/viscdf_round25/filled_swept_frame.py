"""Rigid-coordinate equivalent execution of the filled-sweep diagnostic.

Align BVH axes with the largest primitive at an existing predicted pose.
Rigid transformations preserve every point-to-filled-union distance. Only
bounding-volume traversal changes; the predictor, points, poses and common
whole-body witnesses remain identical. No model fitting/validation rule changes.
"""
import math,sys
import numpy as np
from round25_common import *
import filled_swept_diagnostic as f

BASE_CLASS=f.PrimitiveUnion

class FrameUnion(BASE_CLASS):
    def distance(self,frames,kinds,dims,offsets,points):
        frames=np.asarray(frames,float);kinds=np.asarray(kinds);dims=np.asarray(dims,float);offsets=np.asarray(offsets,float)
        volume=np.asarray([np.prod(d)if k==0 else math.pi*d[0]**2*d[1]if k==1 else 4*math.pi*d[0]**3/3 for k,d in zip(kinds,dims)])
        reference=frames[len(frames)//2]@offsets[int(np.argmax(volume))];rotation=reference[:3,:3];center=reference[:3,3]
        local=np.repeat(np.eye(4)[None],len(frames),axis=0)
        local[:,:3,:3]=np.einsum('ij,njk->nik',rotation.T,frames[:,:3,:3])
        local[:,:3,3]=(frames[:,:3,3]-center)@rotation
        query=(np.asarray(points,float).reshape(-1,3)-center)@rotation
        return super().distance(local,kinds,dims,offsets,query)

def check():
    engine=BASE_CLASS();equivalent=FrameUnion();rng=np.random.RandomState(2026120653);tests=[]
    for kind,d in[(0,[.3,.2,.5]),(1,[.12,.4,0]),(2,[.15,0,0])]:
        frames=np.repeat(np.eye(4)[None],13,axis=0)
        for frame in frames:
            rotation,_=np.linalg.qr(rng.normal(size=(3,3)))
            if np.linalg.det(rotation)<0:rotation[:,0]*=-1
            frame[:3,:3]=rotation;frame[:3,3]=rng.uniform(-.5,.5,3)
        offset=np.eye(4);offset[:3,3]=[.07,-.04,.03];points=rng.uniform(-.8,.8,(600,3))
        expected=engine.distance(frames,[kind],[d],[offset],points);got=equivalent.distance(frames,[kind],[d],[offset],points)
        difference=float(abs(expected-got).max())
        if difference>2e-12:raise RuntimeError('Rigid BVH coordinate transformation changed geometry distances')
        tests.append(dict(kind=kind,poses=13,queries=600,maximum_difference_m=difference))
    version=sha(__file__)[:16];root=TMP/'filled_frame_check'/version;root.mkdir(parents=True,exist_ok=True);namespace=TMP/('filled_frame_check_namespace_'+version);namespace.mkdir(exist_ok=True)
    for name,target in [('TB3',OUT/'TB3'),('TB_D2',root)]:
        link=namespace/name
        if not link.exists():link.symlink_to(target,target_is_directory=True)
    f.PrimitiveUnion=FrameUnion;f.original.OUT=namespace;f.original.swept=f.swept
    f.original.DELAYS=json.loads((f.FILLED/'registration.json').read_text())['latencies_ns']
    rows=f.original.group([i for i in f.original.dd.entries()if i['id']in('V4_0452','boundary_0197')]);counter=[]
    for row in rows:
        old=json.loads((f.FILLED/'trials'/(row['id']+'.json')).read_text());a=np.asarray(row['trial_max_error_m']);b=np.asarray(old['trial_max_error_m'])
        if not np.array_equal(a[:,[0,2,4]],b[:,[0,2,4]])or not np.array_equal(row['joint_common_sweep_witness_error_rad'],old['joint_common_sweep_witness_error_rad']):raise RuntimeError('Rigid distance acceleration changed original whole-body witnesses')
        difference=float(abs(a[:,[1,3]]-b[:,[1,3]]).max())
        if difference>2e-12:raise RuntimeError('Rigid transformed counterexample distance differs')
        counter.append(dict(id=row['id'],maximum_filled_distance_difference_m=difference,body_witnesses_bitwise_identical=True,joint_witnesses_bitwise_identical=True,original_wall_s=old['wall_s'],equivalent_wall_s=row['wall_s']))
    save(f.FILLED/'frame_equivalence.json',dict(passed=True,source_sha256=sha(__file__),canonical_source_sha256=sha(f.__file__),native_build_sha256=sha(f.FILLED/'native_build.json'),tests=tests,counterexamples=counter,
        proof='For rigid H, distance(x,union(T_i*primitive))=distance(H^-1*x,union(H^-1*T_i*primitive)). Aligning the BVH axes is only a coordinate change; all primitive/pose/material samples and common-pose error witnesses are retained. No approximate queries, rounding, search-budget change or coefficient change.',numeric_comparison_tolerance_m=2e-12,new_physical_trials=0))
    print('Rigid filled-union execution equivalence PASS',counter,flush=True)

def run():
    proof=json.loads((f.FILLED/'frame_equivalence.json').read_text())
    if not proof['passed']or proof['source_sha256']!=sha(__file__)or proof['canonical_source_sha256']!=sha(f.__file__)or proof['native_build_sha256']!=sha(f.FILLED/'native_build.json'):raise RuntimeError('Current rigid-coordinate equivalence proof required')
    f.PrimitiveUnion=FrameUnion;original_save=f.original.save;outer_save=f.save
    def marked(path,value):
        if isinstance(value,dict)and 'trial_max_error_m'in value:value=dict(value,rigid_frame_execution_sha256=sha(__file__),rigid_frame_equivalence_sha256=sha(f.FILLED/'frame_equivalence.json'))
        return original_save(path,value)
    def outer(path,value):
        if isinstance(value,dict)and(('metric_order'in value and'rows'in value)or value.get('diagnostic_only')):value=dict(value,rigid_frame_execution_sha256=sha(__file__),rigid_frame_equivalence_sha256=sha(f.FILLED/'frame_equivalence.json'))
        return outer_save(path,value)
    for p in(f.FILLED/'trials').glob('*.json'):
        row=json.loads(p.read_text())
        if row.get('rigid_frame_execution_sha256',sha(__file__))!=sha(__file__):raise RuntimeError('Cached rigid execution changed')
    f.original.save=marked;f.save=outer;f.run()

if __name__=='__main__':
    with allocation('Round25 rigid-coordinate equivalent filled-sweep computation'):
        check()if '--check'in sys.argv else run()
