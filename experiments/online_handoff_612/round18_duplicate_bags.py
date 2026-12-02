"""Remove only byte-verified redundant uncompressed bags; pre-existing originals stay retained."""
import argparse,hashlib
from pathlib import Path
from zipfile import ZipFile
from round18_protocol import stage,enabled
from run_round8_regression import load,save,digest

def run(root):
 enabled('CARE_ROUND18_DELETE_VERIFIED_DUPLICATES');out=stage(root);history=out/'disk/verified_duplicate_bags_deleted.json';deleted=load(history) if history.exists() else []
 for dest in sorted((out/'retained').iterdir()):
  archive=dest/'native_original.zip';manifest=dest/'manifest.json'
  if not archive.exists() or not manifest.exists():continue
  m=load(manifest)
  if digest(archive)!=m['native_raw_zip_sha256']:raise ValueError('Retained original SHA differs')
  tag=dest.name;p=root/'.runtime_tmp'/tag/'baseline/fixed/runtime/outputs/c5_5_vbc_gcdf_regime'/('phase_e_goal_014_live_'+tag)/'run/geometry_observations.bag'
  if not p.exists() or p.is_symlink():continue
  with ZipFile(archive) as z:
   info=z.getinfo('run/geometry_observations.bag')
   if p.stat().st_size!=info.file_size:raise ValueError('Uncompressed raw size differs')
   h=hashlib.sha256()
   with z.open(info) as f:
    for chunk in iter(lambda:f.read(8<<20),b''):h.update(chunk)
   if h.hexdigest()!=digest(p):raise ValueError('Duplicate bag byte SHA differs')
  row=dict(tag=tag,path=str(p),bytes=p.stat().st_size,sha256=h.hexdigest(),retained_archive=str(archive),member=info.filename,
    unique_raw_deleted=False,new_archive_created=False)
  p.unlink();deleted.append(row);save(out/'disk/verified_duplicate_bags_deleted.json',deleted);print(tag,row['bytes'],'duplicate bytes unlinked; retained original untouched',flush=True)
 return deleted
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
