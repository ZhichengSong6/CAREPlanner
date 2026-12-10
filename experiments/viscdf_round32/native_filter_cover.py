"""Offline exact cover for merged targets; never creates a visibility result.

Only immutable producer receipts at the identical pose/head, preceding the
selection, can be combined. The actually carried receipt is mandatory. More
than one irredundant cover is unresolved; no nearest-time choice is made.
"""
import numpy as np

def recover_uncarried(selected,filters):
    """Uniquely index existing query predicates when a merge carries no row.

    Completeness evidence only: this does not identify the native control-flow
    use of those receipts, combine their maps, or infer a new visibility result.
    Every selected target must have one unique irredundant causal exact cover.
    """
    if selected.get('analytical_filters') is not None:return None
    binding=selected.get('filter_binding',{})
    if binding!={'valid':False,'reason':'missing_native_filter_receipt'}:return None
    q=np.asarray(selected.get('q'));p=np.asarray(selected.get('points'),np.float32)
    if q.shape!=(7,) or not np.isfinite(q).all() or p.ndim!=2 or p.shape[1]!=3 or not len(p):return None
    targets={tuple(x) for x in p}
    if len(targets)!=len(p) or not np.isfinite(p).all():return None
    if selected.get('selection_event')!='care_selection_audit_v1_%d_%d'%(selected.get('pid',-1),selected.get('selected_sequence',-1)):return None
    candidates=[]
    for identity,r in sorted(filters.items()):
        if r.get('contract') is not None or identity!=(r.get('pid'),r.get('sequence')) or r.get('pid')!=selected['pid']:continue
        if r.get('sensor_id')!=selected.get('selected_sensor') or not np.array_equal(r.get('q'),q):continue
        if type(r.get('monotonic_ns')) is not int or not r['monotonic_ns']<selected.get('monotonic_ns',0):continue
        points=np.asarray(r.get('points'),np.float32)
        if points.ndim!=2 or points.shape[1]!=3 or not len(points) or not np.isfinite(points).all():continue
        subset={tuple(x) for x in points}
        if not subset or not subset<=targets:continue
        if not all(type(r.get(k)) is bool for k in ('fov_pass','los_pass','final_pass')):return None
        candidates.append((identity,subset,r))
    covers=set()
    def visit(covered,used):
        if len(covers)>1:return
        missing=targets-covered
        if not missing:
            for ident in used:
                if set().union(*(s for k,s,_ in candidates if k in used-{ident}))==targets:return
            covers.add(tuple(sorted(used)));return
        point=min(missing)
        for identity,subset,r in candidates:
            if identity not in used and point in subset:visit(covered|subset,used|{identity})
    visit(set(),set())
    if len(covers)!=1:return None
    identities=next(iter(covers));rows=[r for k,s,r in candidates if k in identities]
    return dict(kind='unique_causal_original_queries_without_carried_receipt',
        selection_event=selected['selection_event'],direct_carried_identity_available=False,
        producer_identities=[dict(pid=k[0],sequence=k[1]) for k in identities],actual_queries=rows,
        target_scope='Exact float32 target union, identical all7 q/head, same producer, strictly earlier receipts; unique irredundant cover.',
        status='Original predicates present and uniquely indexed; which receipt native merge used is unavailable.',
        visibility_recomputed=False,simultaneous_map_or_decision_provenance_claimed=False)

def recover(selected,filters):
    carried=selected.get('analytical_filters')
    if not isinstance(carried,dict):return None
    key=(carried.get('pid'),carried.get('sequence'))
    if filters.get(key)!=carried:return None
    q=np.asarray(selected['q'])
    def points(value):return {tuple(p)for p in np.asarray(value,np.float32).reshape(-1,3)}
    targets=points(selected['points']);candidates=[]
    for identity,r in sorted(filters.items()):
        # AV-R also logs a derived any-target receipt carrying an explicit
        # original filter identity. It is not a second independent original
        # query, nor proof that ALL its targets passed. Only genuine original
        # all-target receipts may cover a persistent-pose merge here.
        if r.get('contract')is not None:continue
        if r.get('pid')!=selected['pid']or r.get('sensor_id')!=selected['selected_sensor']:continue
        if r.get('monotonic_ns',2**64)>selected['monotonic_ns']:continue
        # Distal joints can change self-occlusion even when the selected
        # sensor transform is unchanged. Require all seven coordinates.
        if not np.array_equal(np.asarray(r['q']),q):continue
        if not all(type(r.get(k))is bool and r[k]for k in('fov_pass','los_pass','final_pass')):continue
        subset=points(r['points'])
        if subset and subset<=targets:candidates.append((identity,subset))
    mandatory=next((s for k,s in candidates if k==key),None)
    if mandatory is None:return None
    covers=set()
    def visit(covered,used):
        if len(covers)>1:return
        missing=targets-covered
        if not missing:
            # Every extra receipt must contribute a point not provided by the
            # mandatory receipt and the remaining chosen receipts.
            for identity in used-{key}:
                union=set().union(*(s for k,s in candidates if k in used-{identity}))
                if union==targets:return
            covers.add(tuple(sorted(used)));return
        point=min(missing)
        for identity,subset in candidates:
            if identity not in used and point in subset:visit(covered|subset,used|{identity})
    visit(mandatory,{key})
    if len(covers)!=1:return None
    identities=next(iter(covers))
    return dict(valid=True,kind='unique_exact_merged_native_cover',
        producer_identities=[dict(pid=k[0],sequence=k[1])for k in identities],
        carried_identity=dict(pid=key[0],sequence=key[1]),covered_targets=len(targets),
        eligible_receipts=len(candidates),no_later_receipt_used=True,
        coordinate_rule='Exact float32 conversion used by the recorded D4 tensor; no spatial tolerance.',
        scope='Conjunction of the uniquely bound original per-subset FOV/LOS receipts used for persistent-pose target merging; no fresh query or claim of one simultaneous later map.')
