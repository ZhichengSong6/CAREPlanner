"""Offline actual EtP event durations and paired admission outcomes, no policy changes."""
import argparse,collections,zipfile
import numpy as np
from round26_common import *

def read(tag,relative):
    p=OUT/'windows'/tag/relative
    if p.exists():return p.read_bytes()
    with zipfile.ZipFile(OUT/'paper_windows/round29'/(tag+'.zip'))as z:return z.read('window/'+relative)

def distribution(values):
    a=np.asarray(values,float)
    return dict(n=len(a),p50_s=float(np.percentile(a,50)),p99_s=float(np.percentile(a,99)),max_s=float(a.max()))if len(a)else dict(n=0,p50_s=None,p99_s=None,max_s=None)

def run(tag):
    events=[json.loads(l)for l in read(tag,'viscdf_audit/etp_progress.jsonl').splitlines()]
    results=[json.loads(l)for l in read(tag,'viscdf_audit/etp_decisions.jsonl').splitlines()]
    groups=collections.defaultdict(list)
    for r in events:groups[r.get('sequence')].append(r)
    decisions=[];admissions=[];requests=[]
    for seq,rows in groups.items():
        pending={};submitted=[];candidate={};candidate_wall=0.;ray=0.;wait=0.;last_candidate=None;first_sign=None
        for r in rows:
            kind=r['kind'];stamp=r['monotonic_ns']
            if kind=='candidate_started':candidate[(r['batch_size'],r['index'])]=stamp
            if kind=='candidate_completed':
                c=r['candidate'];start=candidate.pop((r['batch_size'],c['index']),None)
                if start is not None:candidate_wall+=(stamp-start)*1e-9
                ray+=c.get('filter',{}).get('ray_wall_s',0.);last_candidate=stamp
            if kind=='native_replan_requested':submitted.append(r);requests.append(dict(tag=tag,sequence=seq,native_option_sequence=r['native_option_sequence'],phase=r['phase'],monotonic_ns=stamp,token=r.get('observation_token')))
            if kind in('goal_signoff_started','exploration_signoff_started'):
                key=('goal'if kind.startswith('goal')else'exploration',r.get('rank'));pending[key]=stamp
                if key[0]=='exploration'and first_sign is None:first_sign=stamp
            if kind in('goal_signoff_completed','exploration_signoff_completed'):
                phase='goal'if kind.startswith('goal')else'exploration';start=pending.pop((phase,r.get('rank')),None)
                if start is not None:wait+=(stamp-start)*1e-9
                receipt=r['receipt'];req=next((a for a in reversed(submitted)if a['phase']==phase and a['monotonic_ns']<=stamp),None)
                if req is not None:submitted.remove(req)
                paired=receipt.get('accepted')is True and bool(receipt.get('signoff_identity'))and req is not None
                admissions.append(dict(tag=tag,sequence=seq,phase=phase,rank=r.get('rank'),accepted=receipt.get('accepted')is True,reason=receipt.get('reason'),timeout=receipt.get('reason')=='native_signoff_receipt_timeout',native_option_sequence=None if req is None else req['native_option_sequence'],paired_signed=paired,submit_to_receipt_s=(stamp-req['monotonic_ns'])*1e-9 if paired else None,receipt_stamp_scope='actual policy signoff-completed event after native receipt; includes callback/worker scheduling, not pure wire latency',signoff_identity=receipt.get('signoff_identity')))
        decisions.append(dict(sequence=seq,ray_gain_s=ray,candidate_nonray_s=max(0.,candidate_wall-ray),candidate_wall_s=candidate_wall,filter_sort_dispatch_s=(first_sign-last_candidate)*1e-9 if first_sign is not None and last_candidate is not None else None,signoff_wait_s=wait,candidates=len([r for r in rows if r['kind']=='candidate_completed']),full_exploration=any(r['kind']=='decision_completed'and r.get('action')not in('continue_signed_exploration','execute_goal')for r in rows)and candidate_wall>0))
    full=[r for r in decisions if r['full_exploration']];signed=[r['submit_to_receipt_s']for r in admissions if r['paired_signed']];timeouts=sum(r['timeout']for r in admissions)
    output=dict(tag=tag,decisions=decisions,admissions=admissions,request_count=len(requests),completed_admissions=len(admissions),timeout_count=timeouts,timeout_fraction=timeouts/len(admissions)if admissions else None,signed_receipt_delay=distribution(signed),segments={k:distribution([r[k]for r in full if r[k]is not None])for k in('ray_gain_s','candidate_nonray_s','filter_sort_dispatch_s','signoff_wait_s')},all_completed_decision_wall=distribution([r['wall_s']for r in results if r.get('complete')]),full_exploration_decision_wall=distribution([r['wall_s']for r in results if r.get('complete')and r.get('evaluated_candidates',0)>0]),full_exploration_count=len(full),input_hashes={n:__import__('hashlib').sha256(read(tag,n)).hexdigest()for n in('viscdf_audit/etp_progress.jsonl','viscdf_audit/etp_decisions.jsonl')},scope='Actual monotonic events; candidate non-ray includes filtering and Python. Sorting/dispatch interval separately labeled. Partial window-end work excluded from completed durations and explicitly preserved in original qualification.')
    save(OUT/'ETP/metrics'/(tag+'.json'),output)
    print('ETP_METRICS',tag,'full',len(full),'timeouts',timeouts,'/',len(admissions),'signed_p99',output['signed_receipt_delay']['p99_s'],flush=True)
    return output
if __name__=='__main__':run(__import__('sys').argv[1])
