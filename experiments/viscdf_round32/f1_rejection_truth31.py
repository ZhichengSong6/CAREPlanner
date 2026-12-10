"""Additional dev-A F1 evidence, separate from the completed original D2 tables."""
import collections,sys,zipfile
import numpy as np
from common31 import *

def run(index):
    assert index in(6,19,26,39),'Only the four developer-authorized dev-A hard scenes'
    from rejection_truth31 import Truth
    from core_evidence30 import Core
    from host_control import process
    save(OUT/'HOST/offline_jobs'/('F1prime_truth_'+str(index)+'.json'),process(os.getpid()))
    scene=next(r for r in json.loads((R29/'GEN/final_manifest.json').read_text())['scenes']if r['index']==index);assert scene['split']=='development'
    tag=next(p.stem for p in(OUT/'F1/closed_reviews').glob('*.json')if json.loads(p.read_text())['phase']=='dev'and p.stem.startswith('c641f1g%02d'%index))
    capture=OUT/'decision_audit'/tag/'final_gcdf_evidence.jsonl';batches={}
    for row in map(json.loads,capture.open()):
        assert hashlib.sha256(json.dumps(row['curve'],sort_keys=True,separators=(',',':')).encode()).hexdigest()==row['curve_sha256']
        d=row['diagnostic'];key=(str(d['transfer_key'][0]),str(d['transfer_key'][1]),str(d['raw_candidate_stamp_ns']),str(row['batch_stamp_ns']));assert key not in batches;batches[key]=row
    packed=json.loads((OUT/'compression29'/(tag+'.json')).read_text());assert sha(packed['core'])==packed['core_sha256']
    c=Core.__new__(Core);c.tag=tag;c.path=Path(packed['core']);c.z=zipfile.ZipFile(c.path)
    result=c.json('window/result.json');lo=result['clock']['arm_clock_ns'];hi=lo+60_000_000_000
    truth=Truth([[*b['center_m'],*b['size_m']]for b in scene['obstacles']]+[[0,0,-.5,20,20,1]])
    terminal={};rows=[]
    for t,fields,text in c.messages('native/candidate_admission_status.csv',lo,hi):
        if fields.get('admission_stage')=='terminal':terminal[(fields.get('session'),fields.get('sequence'),fields.get('raw_candidate_stamp_ns'))]=fields
    for key,f in terminal.items():
        if f.get('result')=='safe'or f.get('committed')=='1':continue
        identity=key+(f.get('audited_trajectory_stamp_ns'),);batch=batches.get(identity)
        if f.get('safety_gate')=='vbc':kind,evidence='other',dict(reason='UNKNOWN VBC native rejection',native_witness=json.loads(f['vbc_evidence']))
        elif batch is None:kind,evidence='other',dict(reason='No exact four-field bound batch',terminal=f)
        else:kind,evidence=truth.classify(batch)
        rows.append(dict(identity=list(identity),classification=kind,evidence=evidence))
        save(OUT/'F1prime/rejection_truth'/(str(index)+'_progress.json'),dict(index=index,completed=len(rows),total=len(terminal),wall_ns=time.time_ns()))
    value=dict(index=index,tag=tag,rows=rows,counts=dict(collections.Counter(r['classification']for r in rows)),capture_sha256=sha(capture),core_sha256=packed['core_sha256'],original_D2_rules_sha256=sha(OUT/'P3/rejection_truth/rules.json'),only_devA=True,not_an_online_input=True,no_original_D2_table_rewritten=True)
    save(OUT/'F1prime/rejection_truth'/(str(index)+'.json'),value);c.close();print('F1_DEV_REJECTION_TRUTH',index,value['counts'],flush=True)
if __name__=='__main__':
    for index in(6,19,26,39):run(index)
