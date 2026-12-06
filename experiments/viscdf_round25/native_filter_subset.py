"""Describe an actual queried subset without inventing unqueried predicates.

Not a qualification waiver. The plan requires Boolean predicates for each
actual candidate query. Additional retained targets have an explicit typed
not-rechecked status, never a fabricated Boolean. Original raw rows stay intact.
"""
import numpy as np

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
