"""Offline exact cover for merged targets; never creates a visibility result.

Only immutable producer receipts at the identical pose/head, preceding the
selection, can be combined. The actually carried receipt is mandatory. More
than one irredundant cover is unresolved; no nearest-time choice is made.
"""
import numpy as np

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
