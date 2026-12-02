"""Retain small exact request identities and native phase records before deleting bulky runtime logs."""
import argparse,re
from collections import Counter
from pathlib import Path
from zipfile import ZipFile
from audit_mount_envelope import open_bag
from round16_evidence import archive,output
from run_round8_regression import load,save,digest

HEADER='/care_planner/local_planner/replan_request/invariant'

def run(root,tag):
    out=output(root)/'passive'/tag;out.mkdir(parents=True,exist_ok=True);requests=[];receipts=[];logs=[];phases=[];duals=[]
    source=archive(root,tag)
    with ZipFile(source) as z:
        with open_bag(z.read('run/geometry_observations.bag')) as bag:
            topics=bag.get_type_and_topic_info().topics
            for topic,msg,at in bag.read_messages(topics=[HEADER,'/rosout_agg']):
                if topic==HEADER:
                    requests.append(dict(sequence=int(msg.seq),requested_ns=msg.stamp.to_nsec(),received_in_bag_ns=at.to_nsec(),reason=msg.frame_id));continue
                text=msg.msg;record=dict(source=msg.name,level=int(msg.level),header_ns=msg.header.stamp.to_nsec(),bag_ns=at.to_nsec(),text=text)
                if any(key in text for key in ('[PLAN_PHASE]','[QP_ACTIVE_MULTIPLIERS]','[REQUEST_INVARIANT_RECEIPT]','[REQUEST_TRANSPORT_FIX]',
                    '[FINAL_FAILURE','[PLAN_BLOCKED]','replan_exhausted','normal_executable_limit_model_error','joint_state_future','grid_future','[GCDF_STAGE]','[SNAPSHOT_QUERY]',
                    '[LocalSparseSCPPlanner]','[MAP_PIPELINE]','sparse PIQP solve returned')):logs.append(record)
                if '[PLAN_PHASE]' in text:phases.append(record)
                if '[QP_ACTIVE_MULTIPLIERS]' in text:duals.append(record)
                if '[REQUEST_INVARIANT_RECEIPT]' in text:
                    values=dict(re.findall(r'(\w+)=([^\s]+)',text));receipts.append(dict(values,sequence=int(values['sequence']),requested_ns=int(values['requested_ns']),received_ns=int(values['received_ns'])))
        controlled=z.read('logs/controlled.log').decode(errors='replace')
        transport=[line for line in controlled.splitlines() if '[REQUEST_TRANSPORT_FIX]' in line]
        # Keep the original log only as split lines whose native tags are useful
        # for the remaining delay audits, not a second whole-window archive.
    request_ids=Counter((r['sequence'],r['requested_ns']) for r in requests);receipt_ids=Counter((r['sequence'],r['requested_ns']) for r in receipts)
    result=dict(tag=tag,requests=len(requests),receipts=len(receipts),identities_match=request_ids==receipt_ids,
        missing_receipts=[dict(sequence=k[0],requested_ns=k[1],count=v) for k,v in (request_ids-receipt_ids).items()],
        unexpected_receipts=[dict(sequence=k[0],requested_ns=k[1],count=v) for k,v in (receipt_ids-request_ids).items()],
        transport_startup=transport,topics={k:dict(messages=v.message_count,type=v.msg_type) for k,v in topics.items() if 'request' in k or k=='/rosout_agg'},
        phase_records=len(phases),dual_records=len(duals),future_messages=[r for r in logs if 'joint_state_future' in r['text'] or 'grid_future' in r['text']],
        source_archive_sha256=digest(source),scope='Header publication and planner receipt exact(sequence,stamp) multiset, raw rosout_agg message boundaries; no parsing of interleaved console JSON')
    save(out/'requests.json',requests);save(out/'receipts.json',receipts);save(out/'summary.json',result);save(out/'phases.json',phases);save(out/'duals.json',duals)
    with (out/'native_events.jsonl').open('w') as f:
        import json
        for row in logs:f.write(json.dumps(row,separators=(',',':'))+'\n')
    print(tag,'requests/receipts',len(requests),len(receipts),'match',result['identities_match'],'phases',len(phases),'duals',len(duals),flush=True)
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)
