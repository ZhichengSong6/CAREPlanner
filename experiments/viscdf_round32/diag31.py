"""V1-only diagnostic: identical frozen actors, existing passive capture enabled."""
import argparse,copy,importlib.util,sys,types
from common31 import *
HERE=Path(__file__).resolve().parent
sys.path[:0]=[str(HERE/'harness'),str(HERE),str(WORKTREE/'experiments/viscdf_round22/harness')]
def fixture():
    path=ROOT/'.runtime_tmp/viscdf_round25/AVX_final/tree/src/egocentric_arm_planner/scripts/rejection_evidence.py';spec=importlib.util.spec_from_file_location('_unchanged_passive_capture',path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    class Stamp:
        def to_nsec(self):return 123456789
    n=types.SimpleNamespace;candidate=n(header=n(frame_id='base_link',stamp=Stamp(),seq=8),joint_names=['j'+str(i)for i in range(7)],points=[n(positions=[.1]*7,velocities=[.2]*7,time_from_start=n(to_sec=lambda:.03))]);batch=n(header=n(frame_id='base_link',stamp=Stamp()),num_pairs=1,dof=7,original_timestep=[0],source_type=[1],point_flat=[.1,.2,.3],q_linearization_flat=[.1]*7,distance=[-.01],gradient_flat=[.2]*7,approx_body_clearance_m=[.04]);diagnostic=dict(raw_candidate_stamp_ns=9988,transfer_key=('session',2))
    snapshot=lambda:(repr(candidate),repr(batch),copy.deepcopy(diagnostic));before=snapshot();out=TMP/'diag_fixture'/('capture_'+str(time.time_ns())+'.jsonl');out.parent.mkdir(parents=True,exist_ok=True);old=os.environ.get('CARE_REJECTION_EVIDENCE_FILE');os.environ.pop('CARE_REJECTION_EVIDENCE_FILE',None)
    m.capture(candidate,batch,diagnostic,[0],-.003,False,0.);assert not out.exists();os.environ['CARE_REJECTION_EVIDENCE_FILE']=str(out)
    try:m.capture(candidate,batch,diagnostic,[0],-.003,False,0.)
    finally:
        if old is None:os.environ.pop('CARE_REJECTION_EVIDENCE_FILE',None)
        else:os.environ['CARE_REJECTION_EVIDENCE_FILE']=old
    assert snapshot()==before;value=json.loads(out.read_text());assert value['num_pairs']==1 and value['curve']['q']==[[.1]*7]and value['diagnostic']['raw_candidate_stamp_ns']==9988
    save(OUT/'checks/diag_capture'/('check_'+str(time.time_ns())+'.json'),dict(qualified=True,cwd=os.getcwd(),actor_logger_source_sha256=sha(path),log_disabled_does_not_create_file=True,log_enabled_exact_payload=True,input_objects_unchanged=True,fixture_payload_sha256=sha(out)));print('DIAG_EXISTING_CAPTURE_FIXTURE_PASS',os.getcwd(),flush=True)
def register():
    from register_windows import scene_plan
    scenes={s['index']:s for s in json.loads((OUT/'GEN/final_manifest.json').read_text())['scenes']};plans=[]
    for index in[4,6,19,26,39]:
        p=scene_plan(scenes[index],'F0L','dg%02d'%index,'DIAG',rehearsal='DIAG_EQ'if index==4 else'DIAG');p.update(native_record='native_F0L_diag.json',user_stack='F0L-diag',passive_capture=True);plans.append(p)
    plans.append(dict(case='015',scene='nonblocking_box',repeat=1,group='dgold',report_group='DIAG',report_stack='F0L',rehearsal='DIAG',native_record='native_F0L_diag.json',user_stack='F0L-diag',passive_capture=True))
    manifest=OUT/'c/native_F0L_diag.json';original=OUT/'c/native_F0L_scope2.json'
    if not manifest.exists():manifest.write_bytes(original.read_bytes())
    assert sha(manifest)==sha(original)
    p=OUT/'enrollments/DIAG.json';payload=dict(round=31,tests_forbidden=True,model='V1',plans=plans)
    if p.exists():assert json.loads(p.read_text())==payload
    else:save(p,payload)
    save(OUT/'P3/diagnostic_build.json',dict(native_manifest_sha256=sha(manifest),original_F0L_manifest_sha256=sha(original),production_source_changes=0,production_binary_changes=0,only_passive_logging_settings=['CARE_CAPTURE_ALL_FINAL_BATCHES','CARE_REJECTION_EVIDENCE_FILE'],V1_unchanged=True,all_safety_guards_unchanged=True));print('DIAG_REGISTERED_IDENTICAL_ACTORS',sha(manifest),flush=True)
def setup(index,attempt=1):
    os.environ.update(CARE_ROUND25_COHORT='DIAG',CARE_FILE_OPEN_AUDIT='false')
    from register_windows import register as enrollment
    from harness.round25_windows import prepare
    from run_round11_b import tag_for
    rows=enrollment('DIAG');row=rows[index];tag=tag_for(row,attempt);dest=OUT/'decision_audit'/tag;dest.mkdir(parents=True,exist_ok=True)
    output=dest/'final_gcdf_evidence.jsonl';os.environ.update(CARE_CAPTURE_ALL_FINAL_BATCHES='true',CARE_REJECTION_EVIDENCE_FILE=str(output))
    save(OUT/'P3/capture_settings'/(tag+'.json'),dict(tag=tag,index=index,capture_all_final_batches=True,evidence_file=str(output),model='V1',production_manifest_sha256=sha(OUT/'c/native_F0L_diag.json'),coordinator_sha256=sha(__file__),formal_result_eligible=False))
    return tag
def prepare_only(index,attempt):
    tag=setup(index,attempt)
    from readiness_pipe import install
    install(OUT/'windows'/tag)
    from harness.round25_windows import prepare
    record=prepare(index,attempt);env=dict(record['environment'],**record['changes']);assert env['CARE_CAPTURE_ALL_FINAL_BATCHES']=='true';assert env['CARE_REJECTION_EVIDENCE_FILE']==str(OUT/'decision_audit'/tag/'final_gcdf_evidence.jsonl')
    assert env['CARE_ROUND25_COHORT']=='DIAG'and record['environment']['CARE_FILE_OPEN_AUDIT']=='false'
    from disk_accounting import watch,wait_ready
    watch(tag,Path(record['folder']));wait_ready()
    from gate31 import check
    assert check(record)['allowed']
    save(OUT/'checks/diag_phase_prepare'/('check_'+str(time.time_ns())+'.json'),dict(qualified=True,cwd=os.getcwd(),tag=tag,coordinator_sha256=sha(__file__),prepared_native_sha256=record['native_manifest_sha256'],passive_logging_enabled=True,no_simulation=True));print('DIAG_OFFLINE_PREPARE_PASS',os.getcwd(),tag,flush=True)
def run(index,attempt=1):
    setup(index,attempt)
    from run_task29 import run as launch
    return launch('DIAG',index,attempt)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['fixture','register','prepare-only','run']);p.add_argument('--index',type=int,default=0);p.add_argument('--attempt',type=int,default=1);a=p.parse_args();fixture()if a.action=='fixture'else register()if a.action=='register'else prepare_only(a.index,a.attempt)if a.action=='prepare-only'else run(a.index,a.attempt)
