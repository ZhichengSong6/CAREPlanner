"""Independent helper namespace and explicit Round31 user decisions."""
import shutil
from common31 import *
def run():
    source=WORKTREE/'experiments/viscdf_round30';dest=Path(__file__).resolve().parent;records=[]
    if(OUT/'bootstrap31.json').exists():raise RuntimeError('Already enrolled; do not overwrite')
    for p in source.rglob('*'):
        if not p.is_file()or'__pycache__'in p.parts or p.suffix not in('.py','.sh','.cpp'):continue
        q=dest/p.relative_to(source)
        if q.exists():raise RuntimeError('Enrolled destination exists '+str(q))
        text=p.read_text().replace('viscdf_round30','viscdf_round31');q.parent.mkdir(parents=True,exist_ok=True);q.write_text(text);q.chmod(p.stat().st_mode)
        records.append(dict(source=str(p),destination=str(q),parent_sha256=sha(p),namespace_sha256=sha(q)))
    for name in('c','controller','build','runtime_inputs','revision_C'):
        for p in(R30/name).glob('*.json'):
            q=OUT/name/p.name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q);assert sha(p)==sha(q)
    for name in('GEN/final_manifest.json','ETP/active_build.json'):
        p=R30/name;q=OUT/name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
    for p in(R30/'PREREG').glob('*.json'):
        q=OUT/'PREREG'/p.name;q.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,q)
    save(OUT/'bootstrap31.json',dict(wall_ns=time.time_ns(),records=records,parent_commit='a028826',parent_branch='research/viscdf-paper-round30'))
    scratch();disk=json.loads((STUDY/'viscdf_round23/disk_v2/live.json').read_text())
    save(OUT/'protocol.json',dict(round=31,started_wall_ns=time.time_ns(),branch='research/viscdf-paper-round31',formal_limit=85,nonformal_limit=25,tests_forbidden=True,V25=False,bridge=False,selected_model='V1',model_change_cancelled_by_user=True,escape_exception_authorized=True,escape_scope='Only certificate-bound monotone escape and corresponding initial UNKNOWN cells may use min(d0,10mm); h5mm and all other execution checks10mm unchanged; no implementation before evidence.',h_m=.005,normal_signoff_m=.02,normal_execution_m=.01,prior_cells=1227,map_m=.05,ray_sample_m=.025,fixed_mask_cells=22,window_s=60,seed=2026112620,start_disk=disk,brakes=False))
    old=R30/'P0/line_stop.json'
    save(OUT/'DR/legacy_P0_reopening.json',dict(wall_ns=time.time_ns(),authority='User Round31 explicitly reopens P0 with A/B/C rules',previous_stop=str(old),previous_stop_sha256=sha(old),previous_stop_preserved=True,reason='Auxiliary auditor relative/absolute path mismatch; isolated regression and committed fix present',new_namespace=True,all_launches_still_require_R31_P0=True,stop612_untouched=True))
    save(OUT/'DR/user_steering.json',dict(wall_ns=time.time_ns(),V25='User:先不要换25mm吧',bridge_cancelled=True,F1_model='V1',escape='User approved strict certificate-bound min(d0,10mm) exception only',saved_bridge_quota_not_reassigned_to_extra_experiments=True))
    print('ROUND31_ENROLLED',len(records),flush=True)
if __name__=='__main__':run()
