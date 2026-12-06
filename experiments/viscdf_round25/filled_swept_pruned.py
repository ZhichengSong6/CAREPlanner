"""Exact maximum-only evaluation using the existing whole-body upper bounds.

The registered statistics are maxima over actual poses, not a stored field at
every pose. An actual pose whose certified whole-body bound is already below
an evaluated maximum cannot increase that statistic. We skip only that work;
all material supports, predicted filled sets and witness/joint bounds remain.
"""
import sys
import numpy as np
from scipy.spatial import cKDTree
from round25_common import *
import filled_swept_frame as frame
f=frame.f
COUNTS=dict(actual_poses=0,evaluated_poses=0,union_queries=0)

def maximum_only_swept(actual,frames,q21,aligned,qfamily):
    if f.SHAPES is None:f.SHAPES=f.shapes();f.ENGINE=f.PrimitiveUnion()
    p21=f.original.ORACLE.transforms(q21);pfamily=f.original.ORACLE.transforms(qfamily)
    sampled=np.zeros((len(actual),7,2));solid=np.zeros_like(sampled);joint=np.zeros(7)
    for j,link in enumerate(LINKS):
        scale=f.original.LEVER[j];k21=min(8,len(q21));kf=min(8,len(qfamily))
        _,i=cKDTree(q21*scale).query(actual*scale,k=k21,eps=0.);i=np.asarray(i).reshape(len(actual),k21)
        poses=np.concatenate((q21[i],aligned[:,None,:]),axis=1)
        solid[:,j,0],_=f.original.link_witness_error(link,actual,frames,poses)
        _,i=cKDTree(qfamily*scale).query(actual*scale,k=kf,eps=0.);i=np.asarray(i).reshape(len(actual),kf)
        poses=np.concatenate((qfamily[i],poses),axis=1)
        solid[:,j,1],selected=f.original.link_witness_error(link,actual,frames,poses)
        joint=np.maximum(joint,abs(actual-selected).max(axis=0))
        points=np.vstack([p['points']for p in f.original.PARTS if p['link']==link])
        for family,pred in enumerate((p21,pfamily)):
            upper=solid[:,j,family];order=np.argsort(-upper,kind='stable');cursor=0;maximum=0.
            COUNTS['actual_poses']+=len(actual)
            while cursor<len(order):
                # Outward padding affects scheduling only, never distances.
                remaining=order[cursor:];eligible=remaining[upper[remaining]+1e-9>=maximum]
                if not len(eligible):break
                # At most two native BVH builds. When most distances are
                # zero, repeated tiny batches would only add build cost.
                chosen=eligible[:64]if cursor==0 else eligible
                cursor=int(np.flatnonzero(order==chosen[-1])[0])+1
                truth=f.original.world(frames[link][chosen],points)
                distance=f.ENGINE.distance(pred[link],*f.SHAPES[link],truth.reshape(-1,3))
                value=distance.reshape(len(chosen),len(points)).max(axis=1)
                if np.any(value>upper[chosen]+1e-9):raise RuntimeError('Material distance exceeds its original whole-body witness bound')
                sampled[chosen,j,family]=value;maximum=max(maximum,float(value.max()))
                COUNTS['evaluated_poses']+=len(chosen);COUNTS['union_queries']+=1
            # Unqueried entries are aggregation placeholders, not reported
            # per-pose distances. Only sampled[:,:,family].max is consumed by
            # the canonical trial reducer, and its exact maximum is retained.
    if np.any(sampled[:,:,1].max(axis=0)>sampled[:,:,0].max(axis=0)+2e-12)or np.any(solid[:,:,1]>solid[:,:,0]+1e-12):
        raise RuntimeError('Delay-family maximum increased')
    return sampled,solid,joint

def check():
    f.PrimitiveUnion=frame.FrameUnion;f.original.swept=maximum_only_swept
    version=sha(__file__)[:16];root=TMP/'filled_pruned_check'/version;root.mkdir(parents=True,exist_ok=True)
    namespace=TMP/('filled_pruned_namespace_'+version);namespace.mkdir(exist_ok=True)
    for name,target in [('TB3',OUT/'TB3'),('TB_D2',root)]:
        link=namespace/name
        if not link.exists():link.symlink_to(target,target_is_directory=True)
    f.original.OUT=namespace;f.original.DELAYS=json.loads((f.FILLED/'registration.json').read_text())['latencies_ns']
    rows=f.original.group([i for i in f.original.dd.entries()if i['id']in('V4_0452','boundary_0197')]);tests=[]
    for row in rows:
        old=json.loads((f.FILLED/'trials'/(row['id']+'.json')).read_text());a=np.asarray(row['trial_max_error_m']);b=np.asarray(old['trial_max_error_m'])
        if not np.array_equal(a[:,[0,2,4]],b[:,[0,2,4]])or not np.array_equal(row['joint_common_sweep_witness_error_rad'],old['joint_common_sweep_witness_error_rad']):
            raise RuntimeError('Maximum pruning changed whole-body/joint witnesses')
        delta=float(abs(a[:,[1,3]]-b[:,[1,3]]).max())
        if delta>2e-12:raise RuntimeError('Maximum-only filled distance changed')
        tests.append(dict(id=row['id'],maximum_distance_difference_m=delta,whole_body_and_joint_witnesses_bitwise_identical=True,
                          old_wall_s=old['wall_s'],new_wall_s=row['wall_s']))
    save(f.FILLED/'maximum_pruning_checks.json',dict(passed=True,source_sha256=sha(__file__),rows=tests,work_counts=COUNTS,
        canonical_source_sha256=sha(f.__file__),frame_equivalence_sha256=sha(f.FILLED/'frame_equivalence.json'),
        native_build_sha256=sha(f.FILLED/'native_build.json'),numeric_comparison_tolerance_m=2e-12,
        proof='Each original common-pose whole-body bound U_i upper-bounds every material support distance at actual pose i to the predicted filled union. If U_i plus outward1nm scheduling slack is below an already evaluated maximum D, i cannot change max_i d_i. Every unskipped distance uses the unchanged filled engine. No approximate nearest query or model change.',
        new_physical_trials=0,per_pose_placeholders_not_reported=True))
    print('Maximum-only filled sweep checks PASS',tests,COUNTS,flush=True)

def run():
    proof=json.loads((f.FILLED/'maximum_pruning_checks.json').read_text())
    if not proof['passed']or proof['source_sha256']!=sha(__file__)or proof['canonical_source_sha256']!=sha(f.__file__):
        raise RuntimeError('Current maximum-only geometry proof required')
    registration=dict(source_sha256=sha(__file__),proof_sha256=sha(f.FILLED/'maximum_pruning_checks.json'),
        canonical_source_sha256=sha(f.__file__),statistic_unchanged='Per-trial maxima; all original whole-body and joint witnesses unchanged.',
        old_cached_results_preserved=True,new_physical_trials=0,model_rule_changed=False)
    path=f.FILLED/'maximum_pruning_registration.json'
    if path.exists()and json.loads(path.read_text())!=registration:raise RuntimeError('Maximum-only execution definition changed')
    if not path.exists():save(path,registration)
    f.swept=maximum_only_swept
    original_save=f.original.save
    def marked(path,value):
        if isinstance(value,dict)and 'trial_max_error_m'in value:
            value=dict(value,maximum_only_execution_sha256=sha(__file__),maximum_only_proof_sha256=sha(f.FILLED/'maximum_pruning_checks.json'))
        return original_save(path,value)
    f.original.save=marked
    import filled_swept_parallel as scheduler
    scheduler.run()
    rows=[json.loads(p.read_text())for p in(f.FILLED/'trials').glob('*.json')]
    if len(rows)!=2424:raise RuntimeError('Incomplete maximum-only diagnostic aggregation')
    save(f.FILLED/'maximum_pruning_execution.json',dict(complete=True,trials=2424,
        new_maximum_only_rows=sum(r.get('maximum_only_execution_sha256')==sha(__file__)for r in rows),
        earlier_equivalent_rows=sum('maximum_only_execution_sha256'not in r for r in rows),
        registration_sha256=sha(path),qualified=False,new_physical_trials=0))

if __name__=='__main__':
    with allocation('Round25 exact maximum-only offline filled-sweep computation'):
        check()if '--check'in sys.argv else run()
