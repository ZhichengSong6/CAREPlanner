"""Exact producer-selected state lineage for persistent-pose target merges.

Raw actual candidate predicates are never changed. A retained target inherits
only the proof in the immediately preceding producer-selected state, not any
matching earlier query. No visibility statement about a later simultaneous map
is made. Unsupported, discontinuous or contradicted histories fail closed.
"""
import hashlib,json,re
import numpy as np


def points(value):
    a=np.asarray(value,np.float32)
    if a.ndim!=2 or a.shape[1]!=3 or not len(a)or not np.isfinite(a).all():return None
    p={tuple(row)for row in a}
    return p if len(p)==len(a)else None


def obligation(row):
    a=re.fullmatch(r'care_obs_v1_([0-9]+)_[0-9a-f]+',row.get('observation_token',''))
    b=re.fullmatch(r'care_region_v1_([0-9]+)_[0-9a-f]+',row.get('region_token',''))
    return int(a[1])if a and b and a[1]==b[1]else None


def digest(row):return hashlib.sha256(json.dumps(row,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()


class SelectedLineage:
    def __init__(self,filters):self.filters=filters;self.previous={}

    def observe(self,row):
        pid=row.get('pid');seq=row.get('selected_sequence');event=row.get('selection_event')
        previous=self.previous.pop(pid,None)
        if type(pid)is not int or type(seq)is not int or seq<1 or event!='care_selection_audit_v1_%d_%d'%(pid,seq):return None
        target=points(row.get('points'));receipt=row.get('analytical_filters')
        if target is None or not isinstance(receipt,dict)or receipt.get('contract')is not None:return None
        identity=(receipt.get('pid'),receipt.get('sequence'));queried=points(receipt.get('points'));oid=obligation(row)
        q=np.asarray(row.get('q'));mask=np.asarray(row.get('q_vis_joint_mask'))
        if(q.shape!=(7,)or not np.isfinite(q).all()or mask.shape!=(7,)or not np.isin(mask,[0.,1.]).all()
            or oid is None or queried is None or self.filters.get(identity)!=receipt or identity[0]!=pid
            or receipt.get('sensor_id')!=row.get('selected_sensor')or not np.array_equal(receipt.get('q'),q)
            or type(row.get('monotonic_ns'))is not int or type(receipt.get('monotonic_ns'))is not int
            or receipt['monotonic_ns']>row['monotonic_ns']
            or not all(type(receipt.get(k))is bool and receipt[k]for k in('fov_pass','los_pass','final_pass'))):return None
        if not queried<=target:return None
        proof={p:dict(pid=identity[0],sequence=identity[1],source_selection_event=event)for p in queried}
        recovered=None
        if queried!=target:
            if previous is None:return None
            old=previous['row']
            if(old['selected_sequence']+1!=seq or old['monotonic_ns']>=row['monotonic_ns']or
                previous['oid']!=oid or old['selected_sensor']!=row['selected_sensor']or
                not np.array_equal(old['q'],q)or not np.array_equal(old['q_vis_joint_mask'],mask)
                or target!=previous['targets']|queried):return None
            inherited=target-queried
            for r in self.filters.values():
                if(r.get('contract')is not None or r.get('pid')!=pid or r.get('sensor_id')!=row['selected_sensor']
                    or not np.array_equal(r.get('q'),q)
                    or not old['monotonic_ns']<r.get('monotonic_ns',-1)<=row['monotonic_ns']):continue
                tested=points(r.get('points'))
                if tested and tested&inherited and not all(type(r.get(k))is bool and r[k]for k in('fov_pass','los_pass','final_pass')):return None
            proof.update({p:previous['proof'][p]for p in inherited})
            recovered=dict(valid=True,kind='actual_persistent_selected_state_lineage',
                selection_event=event,previous_selection_event=old['selection_event'],
                selected_state_sha256=digest(row),previous_selected_state_sha256=digest(old),
                carried_identity=dict(pid=identity[0],sequence=identity[1]),
                producer_identities=[dict(pid=p,sequence=s)for p,s in sorted({(v['pid'],v['sequence'])for v in proof.values()})],
                target_proofs=[dict(point=[float(v)for v in p],**proof[p])for p in sorted(proof)],
                coordinate_rule='Exact all7 original q values and joint mask; exact float32 D4 target sets. No spatial/time tolerance or nearest-map substitution.',
                scope='Actual contiguous producer-selected obligation state retained at identical pose/head. Current actual candidate receipt plus inherited original target proofs; no new query and no claim of a simultaneous later-map filter.')
        self.previous[pid]=dict(row=row,oid=oid,targets=target,proof=proof)
        return recovered
