"""Offline F1 failure evidence from dev-A only; never reads dev-B or tests."""
import collections,csv,io,re,zipfile
from common31 import *
IDS=[4,6,16,17,19,20,25,26,36,39]
def run():
    rows=[];events_to_replay=[]
    for index in IDS:
        matching=[]
        for p in(OUT/'F1/closed_reviews').glob('*.json'):
            r=json.loads(p.read_text())
            if r['phase']=='dev'and r['index']==IDS.index(index):matching.append(r)
        assert len(matching)==1,'Need exactly one first F1 dev-A result'
        tag=matching[0]['tag'];assert tag.startswith('c641f1g')
        compression=OUT/'compression29'/(tag+'.json');packed=json.loads(compression.read_text());packet=Path(packed['core']);assert sha(packet)==packed['core_sha256']
        with zipfile.ZipFile(packet)as z:
            result=json.loads(z.read('window/result.json'));lo=result['clock']['arm_clock_ns'];hi=lo+60_000_000_000
            hist=collections.Counter();failures=[];holds=[]
            for row in csv.DictReader(io.StringIO(z.read('native/local_planner_summary.csv').decode())):
                t=int(row['%time'])
                if not lo<=t<=hi:continue
                message=','.join([row.get('field.data','')]+row.get(None,[]));fields=dict(re.findall(r'([A-Za-z0-9_]+)=([^\s]+)',message));event=fields.get('event','missing');hist[event]+=1
                if event=='scp_failed':failures.append(dict(sim_s=(t-lo)/1e9,fields=fields,raw_message=message))
                if'exhausted'in event or event=='candidate_replacement_denied':
                    evidence=dict(tag=tag,index=index,sim_s=(t-lo)/1e9,event=event,raw_message=message,raw_message_sha256=hashlib.sha256(message.encode()).hexdigest(),fields=fields)
                    holds.append(evidence);events_to_replay.append(evidence)
            advisory=collections.Counter();recoveries=[]
            for name in z.namelist():
                if name.startswith('window/viscdf_audit/f1_decisions_')and name.endswith('.jsonl'):
                    for line in z.read(name).decode().splitlines():
                        r=json.loads(line);kind=r['kind']
                        if kind.startswith('known_advisory'):advisory[kind]+=1
                        if kind=='replacement_exhaustion_recovery':recoveries.append(r)
            rows.append(dict(index=index,tag=tag,reached=result['reached'],d_min_mm=result['d_min_m']*1000,packet_sha256=sha(packet),native_events=dict(hist),QP_failed_rows=failures,exhaustion_or_denial_events=holds,known_advisory_events=dict(advisory),F1_recovery_dispatch_records=recoveries))
    save(OUT/'F1prime/diagnostic_devA.json',dict(rows=rows,evaluation_only_data_read=False,tests_or_devB_read=False,no_new_model_or_ray_queries=True))
    save(OUT/'F1prime/actual_feedback_replay_inputs.json',dict(rows=events_to_replay,only_devA=True,source='Exact published native/local_planner_summary.csv payloads from SHA-verified first-window cores; no reconstructed message fields'))
    for r in rows:print('F1_LIVENESS',r['index'],r['reached'],{k:v for k,v in r['native_events'].items()if'exhausted'in k or k in('scp_failed','waiting_visibility_obligation')},r['known_advisory_events'],'recovery_dispatches',len(r['F1_recovery_dispatch_records']),flush=True)
if __name__=='__main__':run()
