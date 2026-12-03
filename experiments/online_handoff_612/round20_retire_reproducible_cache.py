"""Direct retirement of closed, reproducible derived caches; no raw inputs."""
import argparse,time,hashlib
from zipfile import ZipFile
from pathlib import Path
from round20_protocol import stage
from run_round8_regression import STUDY,save,digest
from project_storage_budget import project_bytes

def run(root):
 old=root/STUDY/'612_round18';candidates=list((old/'lv/online').glob('*.json'))+list((old/'ta').glob('*.json'))
 # Modern task metrics are final. These are only decompressed numerical
 # scoring scratch files, reproduced from their retained original ZIPs.
 for tag in ['c630soldxr014e'+str(i) for i in (1,2,3)]+['c630soldwlv3014e'+str(i) for i in (1,2,3)]:
  candidates+=list((root/'.runtime_tmp/c612metrics'/tag).rglob('*'))
 rows=[]
 for f in candidates:
  if not f.is_file():continue
  if '612_round18' in f.parts:
   tag=f.stem
   if not (old/'retained'/tag/'native_original.zip').exists():raise ValueError('Cannot regenerate old derived trace '+tag)
  rows.append(dict(path=str(f.relative_to(root)),bytes=f.stat().st_size,sha256=digest(f)))
 receipt=stage(root)/'disk'/('reproducible_cache_'+str(time.time_ns())+'.json')
 report=dict(before_project_bytes=project_bytes(root),items=rows,raw_inputs_deleted=False,new_archives=0,relocations=0,
  reason='Reported R18 full-resolution parsed LV/TA traces, not used by R20; policy/summary and all original ZIPs remain. Closed R20 decompressed numerical scoring scratch is reproducible from protected original ZIPs. No runtime/source/map/calibration/braking or new minimum raw input targeted.')
 save(receipt,report)
 for x in rows:(root/x['path']).unlink()
 # R18 supplements already contain this exact textual extraction. Keep both
 # protected original ZIPs and all braking bytes, retiring only unpacked copies.
 duplicates=[]
 for f in (old/'retained').glob('*/native_events.jsonl'):
  archive=f.with_name('minimal_raw.zip')
  if not archive.exists():continue
  with ZipFile(archive) as z:
   if f.name not in z.namelist():continue
   h=hashlib.sha256()
   with z.open(f.name) as s:
    while True:
     part=s.read(1<<20)
     if not part:break
     h.update(part)
  if h.hexdigest()!=digest(f):raise ValueError('Compressed native event copy differs')
  duplicates.append(dict(path=str(f.relative_to(root)),bytes=f.stat().st_size,sha256=h.hexdigest(),protected=str(archive.relative_to(root)),member=f.name))
 report['byte_identical_event_copies']=duplicates;save(receipt,report)
 for x in duplicates:(root/x['path']).unlink()
 report.update(after_project_bytes=project_bytes(root),bytes_deleted=sum(x['bytes'] for x in rows+duplicates));save(receipt,report)
 print('Reproducible caches directly removed',len(rows),report['bytes_deleted'],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
