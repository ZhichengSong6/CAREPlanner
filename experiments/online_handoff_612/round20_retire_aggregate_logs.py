"""Retire only closed, reported ROS aggregate text logs unused by Round20."""
import argparse,time
from pathlib import Path
from round20_protocol import stage
from run_round8_regression import STUDY,save,digest
from project_storage_budget import project_bytes

def run(root):
 out=stage(root)/'disk';items={}
 for n in (17,18,19):
  for events in (root/STUDY/('612_round'+str(n))/'retained').glob('*/native_events.jsonl'):
   tag=events.parent.name;original=events.parent/'native_original.zip'
   if not original.is_file():continue
   directory=root/'.runtime_tmp'/tag/'baseline/fixed/runtime/outputs/cdf_model_ab'
   for p in directory.glob(tag+'_ros_logs/*/rosout.log*'):
    if not p.is_file():continue
    p=p.resolve()
    if root.resolve() not in p.parents:raise ValueError('Aggregate log outside project')
    items[p]=dict(path=str(p.relative_to(root)),bytes=p.stat().st_size,sha256=digest(p),
      reported_round=n,tag=tag,native_event_records=str(events.relative_to(root)),native_event_sha256=digest(events),
      native_original_preserved=str(original.relative_to(root)),
      reason='Closed reported aggregate logger text unused by R20. Native ROS bag, joint state, commands, audit inputs and braking records remain. Startup text is not claimed byte-identical to native ROS events.')
 # Earlier reported startup/prototype logs may have no retained-event bundle.
 # Their sole original result archive and startup receipts stay untouched.
 for prefix in ('c627','c628','c629'):
  for trial in (root/'.runtime_tmp').glob(prefix+'*'):
   runtime=trial/'baseline/fixed/runtime';archives=list(runtime.glob('*live_'+trial.name+'.zip'))
   if len(archives)!=1:continue
   directory=runtime/'outputs/cdf_model_ab'
   for p in directory.glob(trial.name+'_ros_logs/*/rosout.log*'):
    if not p.is_file():continue
    p=p.resolve()
    if p in items:continue
    items[p]=dict(path=str(p.relative_to(root)),bytes=p.stat().st_size,sha256=digest(p),tag=trial.name,
      original_result_archive_preserved=str(archives[0].relative_to(root)),
      reason='Closed earlier-round startup/aggregate text unused by R20. Original result archive and startup receipts untouched; no state, command, calibration or stopping source targeted.')
 receipt=out/('closed_aggregate_logs_'+str(time.time_ns())+'.json');before=project_bytes(root)
 report=dict(before_project_bytes=before,top10=sorted(items.values(),key=lambda x:x['bytes'],reverse=True)[:10],items=list(items.values()),new_archives=0,relocations=0,only_reported_rounds=True)
 save(receipt,report)
 for p in items:p.unlink()
 report.update(after_project_bytes=project_bytes(root),bytes_deleted=sum(x['bytes'] for x in items.values()));save(receipt,report)
 print('Closed aggregate text logs directly removed',len(items),report['bytes_deleted'],'B; project',report['after_project_bytes'],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
