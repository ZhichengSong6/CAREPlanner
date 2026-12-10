"""Bind native default capture by exact deployment environment and payload SHA."""
import argparse,shutil
from common31 import *
def bind(tag):
    folder=OUT/'windows'/tag;prepared=json.loads((folder/'prepared.json').read_text());private=Path(prepared['folder']);native=json.loads((private/'baseline/runs'/(tag+'.json')).read_text());assert native['status']=='COMPLETE'and not native['result']['cleanup']['remaining']
    env=native['actual_environment'];assert env['CARE_CAPTURE_ALL_FINAL_BATCHES']=='true'
    source=Path(env['CARE_REJECTION_EVIDENCE_FILE']);assert under(source,private)and source.name==tag+'_rejections.jsonl';before=sha(source);target=OUT/'decision_audit'/tag/'final_gcdf_evidence.jsonl';target.parent.mkdir(parents=True,exist_ok=True)
    if not target.exists():shutil.copyfile(source,target)
    assert sha(target)==before==sha(source);records=0;pairs=0;thresholds=set();malformed=0
    for line in target.open():
        r=json.loads(line);curve=r['curve'];assert hashlib.sha256(json.dumps(curve,sort_keys=True,separators=(',',':')).encode()).hexdigest()==r['curve_sha256'];assert curve['stamp_ns']==r['batch_stamp_ns'];n=r['num_pairs'];d=r['dof'];assert d==7 and len(r['point_flat'])==3*n and len(r['q_linearization_flat'])==d*n and len(r['distance'])==n and len(r['original_timestep'])==n;assert len(curve['q'])==len(curve['v'])==len(curve['t']);records+=1;pairs+=n;thresholds.add(r['learned_threshold']);malformed+=r['malformed']
    assert records>0 and thresholds=={.01}
    value=dict(qualified=True,tag=tag,source=str(source),source_sha256=before,retained_file=str(target),retained_sha256=sha(target),records=records,pairs=pairs,malformed_native_batches=malformed,learned_threshold_model_units=.01,occupied_hard_margin_m=0.,native_environment_record_sha256=sha(private/'baseline/runs'/(tag+'.json')),binding='Exact native actual_environment names the producer file; trajectory/batch audited stamp and payload hash validated. No timestamp-nearest substitution.',production_logging_already_enabled_in_F0L=True,adapter_source_sha256=sha(__file__))
    save(OUT/'P3/capture_bindings'/(tag+'.json'),value);print('FINAL_GCDF_CAPTURE_BOUND',tag,records,pairs,flush=True);return value
if __name__=='__main__'and '--infrastructure-check'in __import__('sys').argv:
    from infrastructure_check31 import entry
    entry('bind_capture31',__import__('sys').argv[1:]);raise SystemExit(0)
if __name__=='__main__':bind(__import__('sys').argv[1])
