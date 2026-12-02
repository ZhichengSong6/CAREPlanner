"""Prospective round19 diagnostics and direct, scoped storage retirement."""
import argparse,os,shutil,subprocess,time
from pathlib import Path
from run_round8_regression import STUDY,load,save,immutable,digest
from project_storage_budget import record,project_bytes

W=Path(__file__).resolve().parents[2]
BASELINE='73e8eea'
KEEP=['c628hvwlv0014e1']+['c628hvwlv014e'+str(i) for i in (1,2,3)]

def stage(root):
    p=Path(root)/STUDY/'612_round19';p.mkdir(parents=True,exist_ok=True);return p

def enabled(name):
    if os.environ.get(name)!='true':raise RuntimeError(name+' defaults off')

def enroll(root):
    out=stage(root)
    immutable(out/'protocol.json',dict(baseline=BASELINE,no_release=True,max_goal_armed_windows=13,
        first_gazebo_limit_bytes=78_000_000_000,pause_new_tasks_bytes=92_000_000_000,
        extra_growth_reserve_bytes=10_000_000_000,mainline_h_m=.005,
        mainline_acceleration_rad_s2=[.5]*7,mainline_prior_cells=291,
        current_table_sha256='fb9fc5df85b6f791aef9ea5e938b389e5de6d687d1c18354612b61f8dddb2c8b',
        raw_retention='Preserve L0-L3, XF1n X1-X3, all calibration and online-braking numerical inputs, protected P2 and all new minimum originals through inline report',
        snapshot_requirement='Unique monotonic source version at each actual audit read; full floating confidence hash'))
    return out

def cleanup(root):
    enabled('CARE_ROUND19_RETIRE_REPORTED_RAW');root=Path(root).resolve();out=enroll(root);old=root/STUDY/'612_round18'
    # Keep every original native ZIP: it includes the full online stop state,
    # command and reference streams needed by R1. Only retire unused maps and
    # scratch/runtime copies from already reported non-L experiments.
    before=project_bytes(root);sizes=subprocess.check_output(['du','-x','-B1','-d','2',str(root)],text=True)
    (out/'disk').mkdir(exist_ok=True);(out/'disk/top_before.txt').write_text(sizes)
    targets=[]
    for p in sorted((old/'snapshots').iterdir()):
        if p.is_dir() and p.name not in KEEP:targets.append(p)
    for p in sorted((root/'.runtime_tmp').glob('c628*')):
        if not p.is_dir() or p.name in KEEP or p.name=='c628_build':continue
        for f in sorted(p.rglob('*'),key=lambda f:len(f.parts),reverse=True):
            if f.is_symlink():targets.append(f)
            elif f.is_file() and not f.name.endswith('.zip'):targets.append(f)
    for folder in sorted((old/'contacts').iterdir()):
        if folder.name in KEEP:continue
        for f in folder.rglob('contacts.pbstream'):
            summaries=list(f.parent.glob('*summary*.json'))
            # Formal experiment metrics prove whole-window contacts=0. Other
            # streams are retained unless their own completed summary proves0.
            metrics=list(old.glob('*/metrics/'+folder.name+'/metrics.json'))
            proved=any(load(m).get('S3_native',{}).get('full_contact_bounds')==[0,0] for m in metrics)
            if proved:targets.append(f)
    manifest=[]
    for p in targets:
        if p.is_dir() and not p.is_symlink():
            files=[dict(path=str(f.relative_to(root)),bytes=f.stat().st_size,sha256=digest(f)) for f in p.rglob('*') if f.is_file() and not f.is_symlink()]
            manifest.append(dict(path=str(p.relative_to(root)),directory=True,files=files))
        else:manifest.append(dict(path=str(p.relative_to(root)),directory=False,symlink=p.is_symlink(),bytes=0 if p.is_symlink() else p.stat().st_size,sha256=None if p.is_symlink() else digest(p)))
    previous=out/'disk/retirement_plan.json'
    if previous.exists():shutil.copy2(previous,out/'disk'/('retirement_plan_previous_'+str(time.time_ns())+'.json'))
    save(previous,dict(before_project_bytes=before,items=manifest,
        irreversible=True,new_archives=0,native_original_zips_retained=True,
        protected_GF_GM_retained_pending_LV2_analysis=True,
        authority='Round19 explicitly retires reported E/F/V and unused older evidence; preserve all braking originals. No unique L/X/calibration/P2 input is targeted.'))
    for p in targets:
        if p.is_dir() and not p.is_symlink():shutil.rmtree(p)
        else:p.unlink()
    result=record(root,label='round19_direct_cleanup');result.update(before_project_bytes=before,
        retired_items=len(targets),new_archives=0,native_original_zips_retained=True,
        first_gazebo_gate_pass=result['project_bytes']<=78_000_000_000)
    save(out/'disk/cleanup_result.json',result);print(result,flush=True);return result

def gazebo_gate(root,expected_bytes):
    out=enroll(root);r=record(root,reserve=expected_bytes+10_000_000_000,label='round19_new_task_with_size_estimate')
    if not (out/'disk/cleanup_result.json').exists() or not load(out/'disk/cleanup_result.json')['first_gazebo_gate_pass']:
        raise RuntimeError('Initial78GB gate not met')
    if r['project_bytes']>92_000_000_000:raise RuntimeError('Pause new Gazebo tasks above92GB')
    return r

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['enroll','cleanup','gate']);p.add_argument('workspace',type=Path);p.add_argument('--expected-gb',type=float,default=3.)
    a=p.parse_args();print(cleanup(a.workspace) if a.action=='cleanup' else gazebo_gate(a.workspace,round(a.expected_gb*1e9)) if a.action=='gate' else enroll(a.workspace))
