"""Complete each compressed minimum raw set with actual proposal sidecars."""
import argparse,hashlib
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from round21_protocol import stage
from run_round8_regression import load,save,digest

def run(root,tag):
 out=stage(root);dest=out/'retained'/tag;file=dest/'minimal_raw.zip';manifest=load(dest/'manifest.json');runtime=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';sources=[]
 for suffix in ('observation','occlusion','scene'):
  p=runtime/'outputs/cdf_model_ab'/(tag+'_'+suffix+'.jsonl')
  if p.exists():sources.append((p,p.name))
 p=out/'xr/events'/(tag+'.jsonl')
 if p.exists():sources.append((p,'fixed_replay/'+tag+'.jsonl'))
 rows=[]
 with ZipFile(file,'a',ZIP_DEFLATED,compresslevel=6) as z:
  names=set(z.namelist())
  for source,name in sources:
   st=source.stat();signature=digest(source)
   if name in names:
    if hashlib.sha256(z.read(name)).hexdigest()!=signature:raise ValueError('Raw sidecar changed after retention '+str(source))
   else:z.write(source,name)
   now=source.stat()
   if (now.st_size,now.st_mtime_ns)!=(st.st_size,st.st_mtime_ns):raise ValueError('Raw source still being written')
   rows.append(dict(member=name,source=str(source),bytes=st.st_size,sha256=signature))
 with ZipFile(file) as z:
  if z.testzip() is not None:raise ValueError('Raw supplement CRC mismatch')
 manifest.update(minimal_raw_zip_sha256=digest(file),minimal_raw_zip_bytes=file.stat().st_size,required_proposal_raw_members=rows,minimal_raw_total_bytes=manifest['native_raw_zip_bytes']+file.stat().st_size,proposal_inputs_fully_retained=True)
 save(dest/'manifest.json',manifest);print(tag,'additional proposal originals retained',[(r['member'],r['bytes']) for r in rows],flush=True)
 return manifest
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('tags',nargs='+');a=p.parse_args()
 for tag in a.tags:run(a.root,tag)
