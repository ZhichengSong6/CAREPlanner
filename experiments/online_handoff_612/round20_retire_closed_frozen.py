"""Direct retirement of reported unused R19 frozen prototypes and closed XM."""
import argparse,time
from pathlib import Path
from round20_protocol import stage
from run_round8_regression import STUDY,load,save,digest
from project_storage_budget import project_bytes

TAGS=('c629vxg014e1','c629vxg014e2','c629xg014e1','c629exm014e1','c629exm014e2retry2',
 'c629esmokexg014e1retry2','c629smokexg014e1retry3','c629vsmokexg014e1','c629esmokexm014e1',
 'c629esmokec014e1','c629esmokec014e1retry1','c629esmokelv2014e1retry1',
 'c629esmokexg014e1retry1','c629smokexg014e1retry2',
 'c629exm014e2','c629exm014e2retry1','c629exm014e3')

def run(root):
 out=stage(root);inventory={x['tag']:x for x in load(out/'r1/native_brake_inventory.json')['rows']};used=set()
 for name in ('online_pool.json','extra_online_summary.json'):
  d=load(out/'r1'/name);used.update(x.get('tag') for x in d.get('records',d.get('rows',[])))
 rows=[]
 for tag in TAGS:
  if tag in used or inventory[tag]['events']!=0:raise ValueError('Table recheck still depends on this source')
  retained=root/STUDY/'612_round19/retained'/tag;runtime=root/'.runtime_tmp'/tag/'baseline/fixed/runtime'
  archives=list(runtime.glob('*live_'+tag+'.zip'));native=retained/'native_original.zip'
  if not archives and not native.exists():continue
  if len(archives)!=1:raise ValueError('Expected unique original archive')
  a=archives[0];s=a.stat()
  paths=[str(a.relative_to(root))]
  if native.exists():
   if (s.st_dev,s.st_ino)!=(native.stat().st_dev,native.stat().st_ino):raise ValueError('Unexpected archive duplication')
   paths.append(str(native.relative_to(root)))
  rows.append(dict(tag=tag,paths=paths,bytes=s.st_size,sha256=digest(a),links=s.st_nlink,
   reason='R19 reported unused startup smoke/prototype or explicitly closed56-cell XM. R20 uses exact XG1-XG3 and C/V1-V3 instead. No R1/R2 numerical stop source references this tag; inventory has no monitor-stop events. Prior reports, derived results and source/runtime geometry retained.'))
 before=project_bytes(root);receipt=out/'disk'/('closed_frozen_retirement_'+str(time.time_ns())+'.json')
 report=dict(before_project_bytes=before,top10=sorted(rows,key=lambda r:r['bytes'],reverse=True)[:10],items=rows,new_archives=0,relocations=0,
  irreversible_old_raw_retirement=True,all_R20_minimum_originals_preserved=True,all_table_recheck_sources_preserved=True)
 save(receipt,report)
 for r in rows:
  for p in r['paths']:(root/p).unlink()
  manifest=root/STUDY/'612_round19/retained'/r['tag']/'manifest.json'
  if manifest.exists():
   m=load(manifest);m.update(report_delivered=True,post_report_raw_retired=True,retirement_receipt=str(receipt),native_raw_zip_preserved=False);save(manifest,m)
 report.update(after_project_bytes=project_bytes(root),logical_archive_bytes_retired=sum(r['bytes'] for r in rows));save(receipt,report)
 print('Closed unused frozen archives directly retired',len(rows),report['logical_archive_bytes_retired'],'B; project',report['after_project_bytes'],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
