"""FIFO identity join for the native single-threaded verifier's completed evaluations.

This proves saved snapshot correspondence, not historical callback replay.
Neither a nearby timestamp nor the newest map is used to select a snapshot.
"""
import csv
import json
from pathlib import Path
import re
from round23_common import OUT,WORKTREE,save,sha

def fields(text):
    return dict(re.findall(r'(?:^|\s)([A-Za-z_0-9]+)=([^\s]+)',text))

def run(tag):
    folder=OUT/'windows'/tag;result=json.loads((folder/'result.json').read_text());raw=Path(result['raw_run_directory'])
    joined=json.loads((folder/'map_receipt_join.json').read_text());errors=[];rows=[];counts={}
    roles=[('/trajectory_vbc_selector_node','candidate_vbc_summary.csv'),('/execution_vbc_audit/trajectory_vbc_selector_node','execution_vbc_summary.csv')]
    for node,filename in roles:
        receipts=sorted([r for r in joined['rows'] if r['receipt']['node']==node],key=lambda r:r['receipt']['sequence'])
        if [r['receipt']['sequence'] for r in receipts]!=list(range(1,len(receipts)+1)):errors.append(node+':receipt sequence gap')
        completed=[];without_rpc=0
        with (raw/filename).open() as f:
            for row in csv.DictReader(f):
                text=','.join([row.get('field.data','')]+row.get(None,[]));values=fields(text)
                if float(values.get('confidence_rpc_ms',0))>0:completed.append((int(row['%time']),values))
                else:without_rpc+=1
        counts[node]=dict(receipts=len(receipts),completed_rpc_evaluations=len(completed),no_rpc_outputs=without_rpc)
        # A query can retire through the native recovery-protocol path without
        # publishing a VBC signoff summary. Do not invent that missing output.
        # Check ALL feasible monotone identity alignments. A correspondence is
        # accepted only if its earliest and latest feasible indices coincide.
        def compatible(query,output):
            time,values=output
            return query['receipt']['candidate_stamp_ns']==int(values.get('trajectory_stamp_ns',0))
        earliest=[];cursor=0
        for output in completed:
            while cursor<len(receipts) and not compatible(receipts[cursor],output):cursor+=1
            earliest.append(cursor);cursor+=1
        latest=[];cursor=len(receipts)-1
        for output in reversed(completed):
            while cursor>=0 and not compatible(receipts[cursor],output):cursor-=1
            latest.append(cursor);cursor-=1
        latest.reverse()
        counts[node]['unpublished_or_unreceived_queries']=len(receipts)-len(completed)
        for number,(time,values) in enumerate(completed):
            first,last=earliest[number],latest[number]
            if first>=len(receipts) or last<first:
                errors.append(node+':no complete monotone identity alignment');break
            candidates=[j for j in range(first,last+1) if compatible(receipts[j],(time,values))]
            if len(candidates)!=1:
                errors.append(node+':ambiguous snapshot for evaluation'+str(number));continue
            receipt=receipts[candidates[0]];identity=int(values.get('trajectory_stamp_ns',0));match=True
            rows.append(dict(node=node,evaluation_ordinal=number+1,identity_match=match,trajectory_stamp_ns=identity,
                wire_header_seq=values.get('wire_header_seq'),context_session=values.get('context_request_session'),context_sequence=values.get('context_request_sequence'),
                evaluation_trigger=values.get('evaluation_trigger'),received_summary_ns=time,query_sequence=receipt['receipt']['sequence'],
                snapshot_key=receipt['snapshot_key'],snapshot_sha256=receipt['snapshot_sha256'],
                request_sha256=receipt['receipt']['request_sha256'],response_sha256=receipt['receipt']['response_sha256']))
    output=dict(passed=joined['passed'] and not errors,tag=tag,counts=counts,errors=errors,rows=rows,
        proof='One synchronous QueryConfidence call per evaluate() invocation and one MapUseAudit record immediately after its successful call; ros::spin() single-threaded evaluation. Recovery-protocol returns can issue no VBC summary. Every summary is matched using candidate identity and all feasible monotone query/output alignments. Cross-process ROS timestamps are not used to select a map; observed CSV/client clocks differ by more than1ms. Multiple feasible maps are rejected. The separate measured-state spinner does not evaluate trajectories.',
        scope='Every retained completed native verifier evaluation has one exact server snapshot. No full historical callback replay or arbitrary nearest-time join is claimed.')
    save(folder/'signoff_snapshot_join.json',output)
    print(tag,'DR',output['passed'],counts,'errors',errors[:3],flush=True)
    return output

if __name__=='__main__':
    import sys
    for tag in sys.argv[1:]:run(tag)
