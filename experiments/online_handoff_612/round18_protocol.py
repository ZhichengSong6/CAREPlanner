"""Round18 enrollment, protected inputs and prospective disk gates; no motion."""
import argparse,hashlib,os,re,shutil,subprocess,time
from pathlib import Path
from run_round8_regression import STUDY,load,save,immutable
from project_storage_budget import project_bytes,record

BASELINE='bafbb0c6e5d0174d2c620b3ca1d524bc557c0173'
W=Path(__file__).resolve().parents[2]
OLD_TAGS=['c627wfprime014e1','c627wfprime014e1retry1','c627wfprime014e2retry1','c627wfprime014e3']+['c627wfc014e'+str(i) for i in (1,2,3)]
MAIN_TAGS=['c627'+g+'014e'+str(i) for g in ('gf','gm') for i in (1,2,3)]

def stage(root):
    out=Path(root)/STUDY/'612_round18';out.mkdir(parents=True,exist_ok=True);return out

def enabled(name):
    if os.environ.get(name)!='true':raise RuntimeError(name+' defaults off')

def enroll(root):
    out=stage(root)
    immutable(out/'protocol.json',dict(round=18,baseline=BASELINE,no_release=True,maximum_task_windows=13,
       first_gazebo_max_project_bytes=85_000_000_000,new_task_pause_bytes=95_000_000_000,
       mainline_acceleration_rad_s2=[.5]*7,mainline_prior_cells=291,hard_floor_m=.005,
       current_table_sha256='fb9fc5df85b6f791aef9ea5e938b389e5de6d687d1c18354612b61f8dddb2c8b',
       protect_old_seven_until_S0_derived=True,all_counted_windows_one_fingerprint=True,
       raw_retention='Retain minimal originals through inline report; never remove unique required inputs before derivatives',
       snapshot_requirement='Actual GCDF/VBC/monitor/freshness map identity and full float-confidence hash for every signature'))
    return out

def old_log_plan(root,size_file,target_free=10_500_000_000):
    """Only user-authorized historical Sept/Oct logs; never a current raw set."""
    root=Path(root).resolve();base=root/'logs/c5_5_vbc_gcdf_regime';rows=[]
    for line in Path(size_file).read_text().splitlines():
        size,name=line.split('\t',1);p=root/name
        if p.parent!=base or p.is_symlink() or not p.is_dir():continue
        dates=re.findall(r'20\d{6}',p.name);date=next((d for d in dates if '20260901'<=d<='20261031'),None)
        if date:rows.append((date,int(size),str(p)))
    selected=[];total=0
    for date,size,path in sorted(rows):
        selected.append(dict(path=path,allocated_bytes=size,date=date));total+=size
        if total>=target_free:break
    if total<target_free:raise ValueError('Insufficient explicitly eligible old logs; preserve all')
    return dict(items=selected,expected_freed_bytes=total,scope='Historical Sept/Oct diagnostic logs only; no outputs, source, calibration, XF1n or Round17 task originals',
        old_seven_originals_preserved_until_S0=True,no_new_archive=True)

def cleanup(root,size_file):
    enabled('CARE_ROUND18_CLEANUP');root=Path(root).resolve();out=enroll(root);dest=out/'disk';dest.mkdir(exist_ok=True)
    plan=old_log_plan(root,size_file);before=project_bytes(root);save(dest/'cleanup_plan.json',dict(plan,before_project_bytes=before,wall_ns=time.time_ns()))
    rows=[]
    for item in plan['items']:
        p=Path(item['path']);p.resolve().relative_to(root/'logs/c5_5_vbc_gcdf_regime')
        if p.parent!=root/'logs/c5_5_vbc_gcdf_regime' or p.is_symlink():raise ValueError('Cleanup scope changed')
        shutil.rmtree(p);rows.append(item);save(dest/'deleted.json',rows)
    after=record(root,label='round18_pre_gazebo_cleanup')
    result=dict(before_project_bytes=before,after=after,deleted_directories=len(rows),deleted_expected_bytes=sum(x['allocated_bytes'] for x in rows),
       first_task_disk_gate_pass=after['project_bytes']<=85_000_000_000,unique_required_raw_deleted=False,new_archives=0)
    save(dest/'cleanup_result.json',result);print(result,flush=True);return result

def gazebo_gate(root):
    out=enroll(root);r=record(root,reserve=10_000_000_000,label='round18_new_gazebo_gate_10GB_growth_reserve')
    if not (out/'disk/cleanup_result.json').exists() or not load(out/'disk/cleanup_result.json')['first_task_disk_gate_pass']:
        raise RuntimeError('First-Gazebo85GB cleanup gate not met')
    if not list(out.glob('*/attempts/*.json')) and r['project_bytes']>85_000_000_000:
        raise RuntimeError('First new Gazebo task requires current project<=85GB')
    if r['project_bytes']>95_000_000_000:raise RuntimeError('Round18 pause new tasks above95GB')
    return r

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['enroll','cleanup','gate']);p.add_argument('workspace',type=Path);p.add_argument('--sizes',type=Path);a=p.parse_args()
    if a.action=='cleanup':cleanup(a.workspace,a.sizes)
    elif a.action=='gate':gazebo_gate(a.workspace)
    else:enroll(a.workspace)
