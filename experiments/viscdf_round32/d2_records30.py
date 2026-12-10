"""Identity-level rejection audit; absent executable evidence stays unresolved."""
import collections,math
from core_evidence30 import *
TAGS=['c639g06023e1','c639g19026e1','c639g26028e1','c639g39026e1','c639avr023e1','c639avrg023e1']
def run():
    out=OUT/'P1/D2';rows=[]
    for tag in TAGS:
        c=Core(tag);result=c.json('window/result.json');lo=result['clock']['arm_clock_ns'];hi=lo+60_000_000_000
        messages=c.messages('native/candidate_admission_status.csv',lo,hi);terminal={}
        for t,f,text in messages:
            if f.get('admission_stage')!='terminal':continue
            key=(f.get('session'),f.get('sequence'),f.get('raw_candidate_stamp_ns'))
            if key in terminal and terminal[key][1]!=f:raise RuntimeError('Conflicting terminal identity')
            terminal[key]=(t,f,text)
        rejected=[(key,v)for key,v in terminal.items()if v[1].get('result')!='safe'and v[1].get('committed')!='1'];selectors=c.messages('native/final_gcdf_selector_summary.csv',lo,hi);identities=[];gate=collections.Counter();metric=0;learned_positive_geometry_negative=0;known_other=0
        for key,(t,f,text)in rejected:
            gate[f.get('safety_gate',f.get('result','missing'))]+=1
            value=float(f.get('occupied_volume_min_m','nan'));metric+=math.isfinite(value)and value<0
            # Selector summary lacks the audited stamp. A temporal neighbor is
            # retained as a lead, never promoted to an exact batch binding.
            nearby=[(ts,fields)for ts,fields,_ in selectors if ts<=t and t-ts<=100_000_000]
            lead=nearby[-1]if nearby else None
            positive=lead is not None and float(lead[1].get('d_min','nan'))>0 and math.isfinite(value)and value<0
            learned_positive_geometry_negative+=positive
            classification='未定';reason='Exact audited executable incl. rebased prefix/brake/hold and the final GCDF pair batch were not retained; no exact known-map/mesh correspondence can be proved for this terminal rejection.';vbc=None
            if f.get('safety_gate')=='vbc':
                vbc=json.loads(f['vbc_evidence']);assert vbc['violations'];classification='其他：UNKNOWN VBC拒绝';reason='Native VBC witness directly identifies UNKNOWN spatial/visibility conditions; not a known-occupied GCDF rejection.';known_other+=1
            identities.append(dict(key=list(key),time_ns=t,terminal_fields=f,classification=classification,reason=reason,VBC_witness=vbc,selector_temporal_lead=None if lead is None else dict(time_ns=lead[0],fields=lead[1],exact_identity_binding=False)))
        holds=c.messages('native/local_planner_summary.csv',lo,hi);hold_types=collections.Counter(f.get('event')for _,f,_ in holds if'hold'in f.get('event',''))
        empty={n:len(c.read(n))if n in c.z.namelist()else None for n in('native/audited_candidate_trajectory.csv','native/final_gcdf_risk_summary.csv')}
        row=dict(tag=tag,terminal_candidates=len(terminal),rejected_candidates=len(rejected),native_gate_counts=dict(gate),occupied_geometry_negative_rejections=int(metric),positive_learned_temporal_leads=int(learned_positive_geometry_negative),proven_exact_true_collision=0,proven_learned_false_rejection=0,proven_start_GCDF_illegal=0,known_other_UNKNOWN_VBC=known_other,unresolved=len(rejected)-known_other,empty_audit_stream_bytes=empty,hold_event_counts=dict(hold_types),core_sha256=sha(c.path),reconstruction_not_assumed=True)
        save(out/(tag+'.json'),dict(summary=row,identities=identities));rows.append(row);c.close();print('D2_AUDIT',tag,len(terminal),len(rejected),flush=True)
    save(out/'summary.json',dict(rows=rows,scope='Zero proven counts are evidence limits, not evidence that the causes never occurred. Rejected identities are not callback counts. The unresolved population is not reclassified as a physical other cause.',P2_unavailable='P0 stop prohibits new diagnostic windows'))
if __name__=='__main__':run()
