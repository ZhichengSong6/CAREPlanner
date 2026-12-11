"""Qualify unchanged or expanded persistent AV-R targets using original predicates."""
import numpy as np

from native_filter_any_lineage29 import AnyTargetLineage
from native_filter_lineage import digest, obligation, points
from reuse35 import adapted


class ProducerHistory:
    def __init__(self, filters):
        self.filters=filters
        self.native=AnyTargetLineage(filters)
        self.last={}

    def observe(self, row):
        pid=row.get('pid')
        previous=self.last.pop(pid,None)
        binding=row.get('filter_binding')
        current=self.native.state(row)
        if current is not None and current['queried']==current['target'] and binding=={
                'valid':True,'reason':'exact_native_receipt','pid':pid,
                'sequence':row['analytical_filters']['sequence']}:
            previous_hashes=[]
            sources=[row['analytical_filters']]
            if current['contains_any']:
                sources.append(self.filters[(pid,sources[0]['contract']['native_all_points_filter_identity']['sequence'])])
            self.last[pid]=dict(row=row,hashes=previous_hashes,sources=sources,
                                target=current['target'],target_proofs=current['proof'])
            return None
        if previous is None or not isinstance(binding,dict) or binding.get('valid') is not False:
            return None
        old=previous['row']
        seq=row.get('selected_sequence')
        target=points(row.get('points'))
        old_target=previous['target']
        if (type(seq) is not int or old['selected_sequence']!=seq-1 or
                row.get('selection_event')!=f'care_selection_audit_v1_{pid}_{seq}' or
                target is None or not old_target<=target or
                obligation(old) is None or obligation(old)!=obligation(row) or
                old['observation_token']==row['observation_token'] or old['region_token']==row['region_token'] or
                old['selected_sensor']!=row.get('selected_sensor') or
                not np.array_equal(old['q'],row.get('q')) or
                not np.array_equal(old['q_vis_joint_mask'],row.get('q_vis_joint_mask'))):
            return None
        left,right=old['monotonic_ns'],row.get('monotonic_ns')
        if type(right) is not int or right<=left:
            return None
        carried=row.get('analytical_filters')
        if (binding=={'valid':False,'reason':'missing_native_filter_receipt'} and carried is None):
            pass
        elif (target==old_target and carried in previous['sources'] and binding=={
                'valid':False,'reason':'native_filter_target_mismatch','pid':pid,'sequence':carried['sequence']}):
            pass
        else:
            return None
        added=target-old_target
        later=[]
        for receipt in self.filters.values():
            if (receipt.get('pid')!=pid or receipt.get('sensor_id')!=row['selected_sensor'] or
                    not np.array_equal(receipt.get('q'),row['q']) or
                    not left<receipt.get('monotonic_ns',-1)<=right):
                continue
            if (receipt.get('contract') is not None or points(receipt.get('points'))!=added or
                    not all(receipt.get(k) is True for k in ('fov_pass','los_pass','final_pass'))):
                return None
            later.append(receipt)
        if len(later)!=int(bool(added)):
            return None
        proofs=previous['target_proofs'].copy()
        for point in added:
            proofs[point]=dict(pid=pid,sequence=later[0]['sequence'],source_selection_event=row['selection_event'],
                              actual_combined_point_pass=True,scope='Original added-target native query')
        hashes=previous['hashes']+[digest(old)]
        sources=previous['sources']+later
        self.last[pid]=dict(row=row,hashes=hashes,sources=sources,target=target,target_proofs=proofs)
        return dict(kind='actual_persistent_AVR_producer_history',valid=True,selection_event=row['selection_event'],
                    prior_selection_event=old['selection_event'],selected_state_sha256=digest(row),
                    prior_selection_sha256=hashes,native_source_receipts=sources,original_binding=binding,
                    target_proofs=[dict(point=[float(v) for v in p],**proofs[p]) for p in sorted(proofs)],
                    simultaneous_full_region_recheck_claimed=False,
                    scope='Contiguous selections with same registered obligation ID, producer, sensor, exact seven joint positions and mask. Preserve only original target-level predicate history, with no claim of a fresh merged query.')


def enable():
    module=adapted('qualify_records', [
      ("    selected=[];selection_ids=set();measurement_ids=set();recovered_covers=[];actual_subset_scopes=[];recovered_lineages=[];joint_head_scopes=[];actual_filter_histories=[]",
       "    selected=[];selection_ids=set();measurement_ids=set();recovered_covers=[];actual_subset_scopes=[];recovered_lineages=[];joint_head_scopes=[];actual_filter_histories=[]\n    avr_history=ProducerHistory(filters) if mode=='AV-R' else None"),
      ("            lineage_proof=lineage.observe(r)", """            transition=avr_history.observe(r) if avr_history is not None else None
            lineage_proof=lineage.observe(r)"""),
      ("                from native_filter_cover import recover_uncarried", """                if transition is not None:
                    actual_filter_histories.append(transition)
                    continue
                from native_filter_cover import recover_uncarried"""),
    ],ProducerHistory=ProducerHistory)
    import qualify_records
    qualify_records.qualify=module.qualify
