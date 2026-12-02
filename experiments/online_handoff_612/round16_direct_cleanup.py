"""Directly delete completed runtime copies; never create or relocate an archive."""
import argparse,os,shutil
from pathlib import Path
import psutil
from project_storage_budget import record
from run_round8_regression import STUDY,load,save

def run(root):
    out=root/STUDY/'612_round16';delivery=load(out/'delivery.json')
    if len(delivery['windows'])!=12 or len(delivery['all_22_mount']['windows'])!=12:raise ValueError('Finish all measured window summaries before deleting runtime')
    if len(load(out/'p2/closure_summary.json')['rows'])!=14 or not load(out/'sv/speed_stops/summary.json')['coverage_passed']:raise ValueError('Offline cohorts are incomplete')
    for i in (1,2,3):
        tag='c626fv014e'+str(i)
        if not load(out/'passive'/tag/'summary.json')['identities_match']:raise ValueError('Request receipt extraction incomplete')
        if not (out/'strict'/tag/(tag+'_summary.json')).exists() or not (out/'strict'/tag/'map_checkpoints.json').exists():raise ValueError('Shadow/checkpoint extraction incomplete')
    busy=[]
    for p in psutil.process_iter(['pid','name','username']):
        try:
            if p.uids().real==os.getuid() and p.name() in ('gzserver','gzclient','gazebo','rosmaster') and p.status()!=psutil.STATUS_ZOMBIE:busy.append(p.info)
        except (psutil.NoSuchProcess,psutil.AccessDenied):pass
    if busy:raise RuntimeError('Simulation processes still active: '+repr(busy))
    def measure(label):
        try:return record(root,label=label)
        except RuntimeError:return load(root/'outputs/storage_budget_20261202/latest.json')
    before=measure('direct_runtime_cleanup_before');path=root/'.runtime_tmp'
    if path.is_symlink():raise ValueError('Refuse symlink runtime root')
    children=sorted(p.name for p in path.iterdir()) if path.exists() else []
    receipt=dict(status='deleting',before=before,runtime_children=children,no_archive_created=True)
    save(out/'direct_cleanup.json',receipt)
    if path.exists():shutil.rmtree(path)
    path.mkdir()
    removed=[];protected={'.git','.agents','.codex','.aws'}
    for folder,dirs,files in os.walk(root,followlinks=False):
        dirs[:]=[name for name in dirs if name not in protected and not (Path(folder)/name).is_symlink()]
        for name in files:
            p=Path(folder)/name
            gazebo=name=='gazebo.log' or name.startswith('gazebo.log.') or (name.startswith('gazebo-') and name.endswith('.log'))
            temporary_zip=p.suffix.lower()=='.zip' and root/'outputs' in p.parents
            if gazebo or temporary_zip:
                size=p.lstat().st_size;removed.append(dict(file=str(p.relative_to(root)),bytes=size));p.unlink()
    receipt.update(status='complete',extra_files_deleted=removed,after=measure('direct_runtime_cleanup_after'))
    save(out/'direct_cleanup.json',receipt);print(receipt['after'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);a=p.parse_args()
    if os.getenv('CARE_RUNTIME_DELETE_AFTER_AUDIT')!='true':raise RuntimeError('Explicit direct-cleanup flag required')
    if a.workspace.resolve()!=Path('/home/zhicheng/Project/CAREPlanner'):raise ValueError('Unexpected project root')
    run(a.workspace)
