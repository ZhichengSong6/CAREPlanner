"""Describe a recorded joint-head predicate without inventing FOV/LOS calls."""
import numpy as np

def describe(selected,queries):
    if selected.get('selected_sensor')!=-1 or selected.get('analytical_filters')is not None:return None
    if selected.get('q_vis_joint_mask')!=[1.]*7:return None
    q=np.asarray(selected.get('q'),np.float32);points=np.asarray(selected.get('points'),np.float32)
    if q.shape!=(7,)or points.ndim!=2 or points.shape[1]!=3 or not len(points):return None
    identities=[]
    for identity,row in queries.items():
        if row.get('source')!='viscdf'or row.get('pid')!=selected.get('pid')or row.get('role')!='selection'or row.get('head_ids')!=[0]:continue
        if row.get('sequence',2**64)>=selected['measurement_query_sequence']or row.get('monotonic_ns',2**64)>=selected['monotonic_ns']:continue
        x=np.asarray(row.get('inputs_p_then_q'),np.float32);y=np.asarray(row.get('outputs'),float).reshape(-1)
        if x.shape!=(len(points),10)or not np.all(x[:,3:]==q)or not np.array_equal(x[:,:3],points):continue
        if len(y)!=len(points)or not np.isfinite(y).all()or np.any(y<0):continue
        identities.append(dict(pid=identity[0],sequence=identity[1],minimum_recorded_joint_head_value=float(y.min())))
    if not identities:return None
    return dict(kind='recorded_joint_head_fallback_without_sensor_filter',status='not_executed_by_native_joint_head_branch',selection_event=selected['selection_event'],selected_sensor=-1,
        actual_joint_head_query_identities=identities,
        fov_status='not_executed',los_status='not_executed',final_filter_status='not_executed',
        scope='Exact all7 float32 model coordinates and ordered target inputs, same producer and strictly earlier actual selection query. Head0 predicate was positive. No analytic FOV/LOS Boolean, sensor assignment, physical visibility or safety certificate is inferred. Raw data unchanged.')

def fixture():
    import copy
    from common31 import OUT,ROOT,WORKTREE,json,os,save,sha
    audit=OUT/'windows/c641f1g19026e1/viscdf_audit'
    queries={(r['pid'],r['sequence']):r for p in audit.glob('queries_*.jsonl')for r in map(json.loads,p.open())}
    selected=[r for p in audit.glob('selected_*.jsonl')for r in map(json.loads,p.open())];proofs=[]
    for r in selected:
        if r['selected_sequence']not in(1,3):continue
        value=describe(r,queries);assert value;proofs.append(value)
        for key,bad_value in [('selected_sensor',0),('q',[1.]*7),('points',[[9.,9.,9.]]),('measurement_query_sequence',1)]:
            bad=copy.deepcopy(r);bad[key]=bad_value;assert describe(bad,queries)is None
    assert len(proofs)==2
    label='project'if os.getcwd()==str(ROOT)else'worktree';assert os.getcwd()in(str(ROOT),str(WORKTREE))
    save(OUT/'F1/checks'/('union_scope_'+label+'.json'),dict(qualified=True,cwd=os.getcwd(),source_sha256=sha(__file__),actual_selected_rows_checked=2,negative_mutations=8,no_new_model_or_ray_query=True,proofs=proofs))
    print('JOINT_HEAD_SCOPE_FIXTURE_PASS',os.getcwd(),flush=True)

if __name__=='__main__':fixture()
