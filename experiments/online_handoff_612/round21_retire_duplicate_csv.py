"""Directly delete byte-identical unpacked CSV copies; protected originals stay."""
import argparse,hashlib,time
from pathlib import Path
from zipfile import ZipFile
from round21_protocol import stage
from run_round8_regression import STUDY,save,digest
from project_storage_budget import project_bytes

def run(root,tags):
 out=stage(root)/'disk';receipt=out/('duplicate_csv_'+str(time.time_ns())+'.json');rows=[];before=project_bytes(root)
 for tag in tags:
  protected=list((root/STUDY).glob('612_round*/retained/'+tag+'/native_original.zip'))
  runtime=root/'.runtime_tmp'/tag/'baseline/fixed/runtime'
  if len(protected)==1:archive=protected[0]
  elif not protected and tag.startswith(('c627','c628','c629')):
   originals=list(runtime.glob('*live_'+tag+'.zip'))
   if len(originals)!=1:continue
   archive=originals[0]  # Old closed sole original stays in place, immutable.
  else:continue
  from zipfile import is_zipfile
  if not is_zipfile(archive):continue
  signature=digest(archive)
  with ZipFile(archive) as z:
   names=set(z.namelist())
   run_dirs=list((runtime/'outputs/c5_5_vbc_gcdf_regime').glob('*/run'))+list((runtime/'logs/c5_5_vbc_gcdf_regime').glob('*/run'))
   scratch=root/'.runtime_tmp'/tag/'scratch'
   run_dirs+=list(scratch.glob('packing/*/run'))+list(scratch.glob('careplanner_c5_bundle.*/run'))
   for run in run_dirs:
    for file in run.iterdir():
     if not file.is_file() or file.suffix not in ('.csv','.log'):continue
     member='run/'+file.name
     if member not in names or z.getinfo(member).file_size!=file.stat().st_size:continue
     h=hashlib.sha256()
     with z.open(member) as f:
      while True:
       part=f.read(1<<20)
       if not part:break
       h.update(part)
     if digest(file)!=h.hexdigest():continue
     rows.append(dict(path=str(file.relative_to(root)),bytes=file.stat().st_size,sha256=h.hexdigest(),protected_archive=str(archive.relative_to(root)),archive_sha256=signature,member=member))
     save(receipt,dict(before_project_bytes=before,items=rows,unique_raw_deleted=False,new_archives=0,relocations=0))
     file.unlink()
  print(tag,'duplicate CSV/log copies directly removed',sum(x['bytes'] for x in rows if tag in x['path']),flush=True)
 save(receipt,dict(before_project_bytes=before,after_project_bytes=project_bytes(root),items=rows,unique_raw_deleted=False,new_archives=0,relocations=0))

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tags',nargs='+');a=p.parse_args();run(a.workspace,a.tags)
