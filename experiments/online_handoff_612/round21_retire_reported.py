"""Irreversible direct retirement of reported, unused R20 originals; no new archives."""
import argparse,os
from pathlib import Path
from zipfile import ZipFile
from round21_protocol import stage,enabled
from run_round8_regression import STUDY,load,save,digest
from project_storage_budget import record

def run(root):
 enabled('CARE_ROUND21_RETIRE_REPORTED');old=root/STUDY/'612_round20';out=stage(root)/'disk';out.mkdir(exist_ok=True)
 assert (old/'final/retention_seal.json').exists() and (old/'final/native_summary.json').exists()
 before=record(root,label='round21_retire_unused_R20_before');targets=[]
 unused=[p for p in (old/'retained').iterdir() if 'smoke' in p.name or p.name=='c630xr014e1']
 for d in unused:
  # All closed R20 smokes/excluded attempts have delivered safety derivatives.
  assert (old/'contacts'/d.name/'window.json').exists() or list((old/'contacts'/d.name).glob('attempt_*/round21_contact_retirement.json'))
  targets.extend(p for p in d.rglob('*') if p.is_file())
 for n in (1,2,3):
  tag='c630sxd014e'+str(n);d=old/'retained'/tag
  assert (old/'xf/dependencies'/tag/'result.json').exists()
  assert (old/'xd/outside_dependencies'/(tag+'.json')).exists()
  with ZipFile(d/'minimal_raw.zip') as z:
   assert 'native_events.jsonl' in z.namelist() and 'maps.npz' in z.namelist()
  assert (old/'floor'/tag/(tag+'_physical.npz')).exists()
  targets.append(d/'native_original.zip')
 # Remove all aliases of exactly these retired archive inodes. Protect required
 # XR/LV and donor XG content: never traverse source trees for deletion.
 ids={(p.stat().st_dev,p.stat().st_ino) for p in targets};aliases=[]
 for base in (root/'.runtime_tmp',root/'logs'):
  if not base.exists():continue
  for here,dirs,files in os.walk(base):
   for name in files:
    p=Path(here)/name
    try:s=p.stat()
    except FileNotFoundError:continue
    if (s.st_dev,s.st_ino) in ids:aliases.append(p)
 targets=list(dict.fromkeys(targets+aliases));rows=[]
 for p in targets:
  st=p.stat();rows.append(dict(path=str(p.relative_to(root)),size=st.st_size,sha256=digest(p),deleted=False))
 manifest=dict(before=before,items=rows,irreversible=True,new_archives=0,relocations=0,
  reason='R20 delivered unused smoke/excluded originals; XD large native bundle retired only after complete dependency/physical report, preserving XD sampled physical-state derivatives, maps, events and exact dependency-cell statistics; the delivered XD original state/command/pointcloud bundle is irreversibly retired, not recoverable from derivatives. Required XR1-3/LV1-3/XG1-3 and all calibration/stop records unchanged.')
 save(out/'retired_reported_originals.json',manifest)
 for p,item in zip(targets,rows):
  p.unlink();item['deleted']=True
 save(out/'retired_reported_originals.json',manifest);manifest['after']=record(root,label='round21_retire_unused_R20_after');save(out/'retired_reported_originals.json',manifest)
 print('Retired',len(rows),'files; project GB',manifest['after']['project_bytes']/1e9,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
