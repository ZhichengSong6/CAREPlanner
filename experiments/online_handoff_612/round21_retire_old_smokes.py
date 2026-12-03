"""Direct retirement of already reported obsolete R17 smoke/profile bundles."""
import argparse,os
from pathlib import Path
from round21_protocol import stage,enabled
from run_round8_regression import STUDY,load,save,digest
from project_storage_budget import record
TAGS=['c627dp014e1','c627dpt014e1','c627wcs014e1','c627dpg014e1retry4','c627dpg014e1retry2','c627wfsmoke014e1retry3','c627dpc014e1','c627wfsmoke014e1retry4','c627wfsmoke014e1retry2','c627dpg014e1retry3']
def run(root):
 enabled('CARE_ROUND21_RETIRE_OLD_SMOKES');dest=stage(root)/'disk/retired_R17_smokes.json'
 if dest.exists():return load(dest)
 old=root/STUDY/'612_round17';targets=[];summaries=[]
 for tag in TAGS:
  receipts=[(p,r) for p in old.glob('*/attempts/*.json') for r in load(p) if r.get('tag')==tag]
  assert len(receipts)==1 and not receipts[0][1]['valid'];summaries.append(dict(tag=tag,file=str(receipts[0][0]),sha256=digest(receipts[0][0])))
  targets.extend((root/'.runtime_tmp'/tag/'baseline/fixed/runtime').glob('CAREPlanner_C5_RESULT_*'+tag+'.zip'))
 ids={(p.stat().st_dev,p.stat().st_ino) for p in targets};aliases=[]
 for base in [root/'.runtime_tmp',root/'logs',old/'retained']:
  for here,dirs,files in os.walk(base):
   for name in files:
    p=Path(here)/name
    try:s=p.stat()
    except FileNotFoundError:continue
    if (s.st_dev,s.st_ino) in ids:aliases.append(p)
 targets=list(dict.fromkeys(targets+aliases));items=[dict(path=str(p.relative_to(root)),bytes=p.stat().st_size,sha256=digest(p),deleted=False) for p in targets]
 data=dict(before=record(root,label='round21_obsolete_smoke_before'),items=items,summary_receipts=summaries,irreversible=True,new_archives=0,relocations=0,reason='Already reported R17 excluded smokes and CPU profile captures, no current R21 analysis requires these raw bundles. Their original raw data is irreversibly retired. All current required donors, LV/XR originals, calibration/validation and online stopping records remain untouched.')
 save(dest,data)
 for p,row in zip(targets,items):p.unlink();row['deleted']=True
 data['after']=record(root,label='round21_obsolete_smoke_after');save(dest,data);print('Project bytes',data['after']['project_bytes'],flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
