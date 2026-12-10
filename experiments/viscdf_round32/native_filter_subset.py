"""Describe an actual queried subset without inventing unqueried predicates.

Not a qualification waiver. The plan requires Boolean predicates for each
actual candidate query. Additional retained targets have an explicit typed
not-rechecked status, never a fabricated Boolean. Original raw rows stay intact.
"""
import numpy as np

def actual_history(selected,filters):
    """Report immutable actual predicates, including negative/older subsets.

    A logging completeness check must not silently demand that every selected
    point was accepted on a single map. Uncovered points stay explicitly
    uncovered; no coordinate snapping or visibility inference is performed.
    """
    carried=selected.get('analytical_filters')
    if not isinstance(carried,dict)or carried.get('contract')is not None:return None
    key=(carried.get('pid'),carried.get('sequence'))
    if filters.get(key)!=carried or key[0]!=selected.get('pid'):return None
    if carried.get('sensor_id')!=selected.get('selected_sensor')or not np.array_equal(carried.get('q'),selected.get('q')):return None
    if carried.get('monotonic_ns',2**64)>selected.get('monotonic_ns',0):return None
    if not all(type(carried.get(k))is bool for k in('fov_pass','los_pass','final_pass')):return None
    rows=[]
    for identity,row in sorted(filters.items()):
        if row.get('contract')is not None or identity[0]!=key[0]or row.get('sensor_id')!=selected['selected_sensor']:continue
        if row.get('monotonic_ns',2**64)>selected['monotonic_ns']or not np.array_equal(row.get('q'),selected['q']):continue
        rows.append(dict(producer_identity=dict(pid=identity[0],sequence=identity[1]),original_points=row['points'],fov_pass=row['fov_pass'],los_pass=row['los_pass'],final_pass=row['final_pass'],monotonic_ns=row['monotonic_ns']))
    queried={tuple(p)for p in np.asarray(carried['points'],np.float32)}
    targets=[dict(point=p,carried_query_status='queried'if tuple(np.asarray(p,np.float32))in queried else'not_in_carried_query')for p in selected['points']]
    return dict(kind='actual_native_filter_history_without_full_target_recheck',status='original_query_predicates_recorded; selected_target_recheck_not_claimed',
        selection_event=selected['selection_event'],carried_identity=dict(pid=key[0],sequence=key[1]),actual_carried_query=carried,selected_target_scopes=targets,actual_earlier_queries=rows,
        negative_original_queries=sum(not r['final_pass']for r in rows),
        scope='Actual same-producer, identical all7 q and sensor, strictly causal raw predicates. Includes original negative receipts. No floating-point coordinate snapping, nearest-time selection, conjunction across different maps, or visibility assertion for unqueried selected targets.')

def history_fixture():
    import copy
    from common31 import OUT,ROOT,WORKTREE,json,os,save,sha
    audit=OUT/'windows/c641f1g39026e1/viscdf_audit'
    filters={(r['pid'],r['sequence']):r for p in audit.glob('filters_*.jsonl')for r in map(json.loads,p.open())}
    selected=[r for p in audit.glob('selected_*.jsonl')for r in map(json.loads,p.open())];row=next(r for r in selected if r['selected_sequence']==7)
    proof=actual_history(row,filters);assert proof and proof['negative_original_queries']>0
    assert any(r['carried_query_status']=='not_in_carried_query'for r in proof['selected_target_scopes'])
    for key,value in [('q',[1.]*7),('selected_sensor',-1),('monotonic_ns',1)]:
        bad=copy.deepcopy(row);bad[key]=value;assert actual_history(bad,filters)is None
    bad=copy.deepcopy(row);bad['analytical_filters']['final_pass']=False;assert actual_history(bad,filters)is None
    assert os.getcwd()in(str(ROOT),str(WORKTREE));label='project'if os.getcwd()==str(ROOT)else'worktree'
    save(OUT/'F1/checks'/('actual_filter_history_'+label+'.json'),dict(qualified=True,cwd=os.getcwd(),source_sha256=sha(__file__),actual_raw_case_checked=True,negative_cases=4,no_new_visibility_query=True,proof=proof))
    print('ACTUAL_FILTER_HISTORY_FIXTURE_PASS',os.getcwd(),flush=True)

def describe(selected,filters):
    carried=selected.get('analytical_filters')
    if not isinstance(carried,dict)or carried.get('contract')is not None:return None
    key=(carried.get('pid'),carried.get('sequence'))
    if filters.get(key)!=carried:return None
    if carried.get('pid')!=selected.get('pid')or carried.get('sensor_id')!=selected.get('selected_sensor'):return None
    if carried.get('monotonic_ns',2**64)>selected.get('monotonic_ns',0):return None
    if not np.array_equal(np.asarray(carried.get('q')),np.asarray(selected.get('q'))):return None
    if not all(type(carried.get(k))is bool for k in('fov_pass','los_pass','final_pass')):return None
    def points(value):return {tuple(p)for p in np.asarray(value,np.float32).reshape(-1,3)}
    targets=points(selected['points']);queried=points(carried['points']);missing=targets-queried
    if not queried or not queried<targets:return None
    eligible=[]
    for identity,row in filters.items():
        if row.get('contract')is not None or row.get('pid')!=selected['pid']or row.get('sensor_id')!=selected['selected_sensor']:continue
        if row.get('monotonic_ns',2**64)>selected['monotonic_ns']or not np.array_equal(row.get('q'),selected['q']):continue
        eligible.append(identity)
        # An existing result, positive or negative, must not be relabeled
        # "not rechecked" just because its binding is inconvenient.
        if points(row['points'])&missing:return None
    return dict(kind='actual_original_filter_for_selected_subset',producer_identity=dict(pid=key[0],sequence=key[1]),
        queried_targets=[[float(v)for v in p]for p in sorted(queried)],selected_targets_not_rechecked=[[float(v)for v in p]for p in sorted(missing)],
        fov_pass=carried['fov_pass'],los_pass=carried['los_pass'],final_pass=carried['final_pass'],
        unqueried_status='not_rechecked_by_original_full_filter',eligible_original_query_identities=[dict(pid=p,sequence=s)for p,s in sorted(eligible)],
        coordinate_rule='Exact float32 conversion used for recorded D4 target coordinates; q equality requires all seven original double values.',
        scope='Three Boolean predicates describe only the actual carried native query inputs. No Boolean predicate is asserted for the additional retained targets. No offline ray query or raw rewrite.')
