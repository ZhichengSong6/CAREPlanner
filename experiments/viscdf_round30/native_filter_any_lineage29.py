"""Exact persistent AV-R ANY-target provenance, including known failed points.

This binds recorded historical scopes; it never declares all retained targets
visible or rechecked at the merged selection. No geometry is recomputed.
"""
import numpy as np
from native_filter_lineage import points,obligation,digest

class AnyTargetLineage:
    def __init__(self,filters):self.filters=filters;self.previous={}

    def state(self,row):
        pid=row.get('pid');seq=row.get('selected_sequence');receipt=row.get('analytical_filters');target=points(row.get('points'))
        if type(pid)is not int or type(seq)is not int or seq<1 or row.get('selection_event')!='care_selection_audit_v1_%d_%d'%(pid,seq)or target is None or not isinstance(receipt,dict):return None
        key=(receipt.get('pid'),receipt.get('sequence'));queried=points(receipt.get('points'));oid=obligation(row)
        q=np.asarray(row.get('q'));mask=np.asarray(row.get('q_vis_joint_mask'))
        if queried is None or not queried<=target or oid is None or self.filters.get(key)!=receipt or key[0]!=pid or q.shape!=(7,)or not np.isfinite(q).all()or mask.shape!=(7,)or not np.isin(mask,[0.,1.]).all()or receipt.get('sensor_id')!=row.get('selected_sensor')or not np.array_equal(receipt.get('q'),q)or type(row.get('monotonic_ns'))is not int or type(receipt.get('monotonic_ns'))is not int or receipt['monotonic_ns']>row['monotonic_ns']:return None
        if not all(type(receipt.get(k))is bool and receipt[k]for k in('fov_pass','los_pass','final_pass')):return None
        contract=receipt.get('contract');base=None
        if contract is None:flags=[True]*len(queried)
        else:
            if contract.get('kind')!='AVR_any_target':return None
            identity=contract.get('native_all_points_filter_identity',{});base=self.filters.get((identity.get('pid'),identity.get('sequence')))
            flags=contract.get('point_passes')
            if base is None or base.get('contract')is not None or base.get('pid')!=pid or base.get('sensor_id')!=row['selected_sensor']or not np.array_equal(base.get('q'),q)or points(base.get('points'))!=queried or base.get('monotonic_ns',2**64)>receipt['monotonic_ns']or type(flags)is not list or len(flags)!=len(queried)or not all(type(x)is bool for x in flags)or not any(flags)or type(contract.get('native_all_points_accepted'))is not bool or base.get('final_pass')!=contract['native_all_points_accepted']:return None
            if not all(type(base.get(k))is bool for k in('fov_pass','los_pass','final_pass')):return None
        proof={tuple(p):dict(pid=pid,sequence=key[1],source_selection_event=row['selection_event'],actual_combined_point_pass=flag,base_all_points_filter=None if base is None else dict(pid=base['pid'],sequence=base['sequence']),scope='Original recorded point-pass flag, not a current-map O2/O3 visibility label')for p,flag in zip(np.asarray(receipt['points'],np.float32),flags)}
        return dict(row=row,oid=oid,target=target,queried=queried,proof=proof,contains_any=contract is not None)

    def observe(self,row):
        pid=row.get('pid');previous=self.previous.pop(pid,None);current=self.state(row)
        if current is None:return None
        result=None
        if current['queried']!=current['target']:
            if previous is None:return None
            old=previous['row'];new=current['row'];inherited=current['target']-current['queried']
            if old['selected_sequence']+1!=new['selected_sequence']or not old['monotonic_ns']<new['analytical_filters']['monotonic_ns']<=new['monotonic_ns']or previous['oid']!=current['oid']or old['selected_sensor']!=new['selected_sensor']or not np.array_equal(old['q'],new['q'])or not np.array_equal(old['q_vis_joint_mask'],new['q_vis_joint_mask'])or current['target']!=previous['target']|current['queried']or not inherited<=previous['proof'].keys():return None
            for receipt in self.filters.values():
                if receipt.get('pid')!=pid or receipt.get('sensor_id')!=new['selected_sensor']or not np.array_equal(receipt.get('q'),new['q'])or not old['monotonic_ns']<receipt.get('monotonic_ns',-1)<=new['monotonic_ns']:continue
                tested=points(receipt.get('points'))
                if tested and tested&inherited:return None
            current['proof'].update({p:previous['proof'][p]for p in inherited});current['contains_any']|=previous['contains_any']
            if current['contains_any']:
                result=dict(kind='actual_persistent_ANY_target_scope_lineage',valid=True,selection_event=new['selection_event'],previous_selection_event=old['selection_event'],selected_state_sha256=digest(new),previous_selected_state_sha256=digest(old),current_original_query_identity=dict(pid=pid,sequence=new['analytical_filters']['sequence']),target_proofs=[dict(point=[float(v)for v in p],**current['proof'][p])for p in sorted(current['proof'])],current_actual_query_predicates={k:new['analytical_filters'][k]for k in('fov_pass','los_pass','final_pass')},whole_merged_target_filter='not_one_simultaneous_original_filter',whole_merged_target_visibility=None,negative_point_passes_preserved=sum(not r['actual_combined_point_pass']for r in current['proof'].values()),scope='Same7 double q values/head/mask, contiguous selected obligation, exact float32 target union. Historical ANY-target pass/fail statuses retained. No recheck, no map substitution, no claim all merged points passed.')
        self.previous[pid]=current
        return result
