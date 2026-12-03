"""Recover an excluded exposure from complete originals; never mark it a valid experiment."""
import argparse,hashlib,json,os
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from round20_protocol import stage
from run_round8_regression import load,save,digest

def run(root,tag):
 out=stage(root);rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';archive=next(rt.glob('*live_'+tag+'.zip'))
 source=rt/'outputs/c5_5_vbc_gcdf_regime'/('phase_e_goal_014_live_'+tag)/'run'
 if not (source/'geometry_observations.bag').is_file():raise ValueError('Complete original geometry bag missing')
 before=digest(archive);target=Path(str(archive)+'.recovering');bad=[];manifest={}
 # Existing non-raw analysis metadata can be preserved only if readable.
 with ZipFile(archive) as old,ZipFile(target,'w',ZIP_DEFLATED,compresslevel=6) as new:
  for item in old.infolist():
   if item.filename.startswith('run/') or item.filename=='MANIFEST.txt':continue
   try:data=old.read(item.filename)
   except Exception as e:bad.append(dict(member=item.filename,error=str(e)));continue
   new.writestr(item.filename,data);manifest[item.filename]=hashlib.sha256(data).hexdigest()
  for p in sorted(source.rglob('*')):
   if not p.is_file():continue
   name='run/'+str(p.relative_to(source));new.write(p,name);manifest[name]=digest(p)
  new.writestr('RECOVERY_MANIFEST.json',json.dumps(dict(excluded=True,source_files=manifest,original_archive_sha256=before,reason='Interrupted supervisor packing; complete original run directory retained. No physical or control samples reconstructed.'),sort_keys=True))
 with ZipFile(target) as z:
  if z.testzip() is not None:raise ValueError('Recovered ZIP integrity failure')
  for name,sha in manifest.items():
   if hashlib.sha256(z.read(name)).hexdigest()!=sha:raise ValueError('Recovered source-byte mismatch '+name)
 os.replace(target,archive)
 save(out/'exclusions'/(tag+'_archive_recovery.json'),dict(tag=tag,excluded=True,original_archive_sha256=before,recovered_archive_sha256=digest(archive),source_geometry_bag_sha256=digest(source/'geometry_observations.bag'),source_geometry_bytes=(source/'geometry_observations.bag').stat().st_size,all_original_source_hashes=manifest,unreadable_old_nonraw_members=bad,source_deleted=False,counts_as_armed_exposure=True))
 print('Excluded raw exposure recovered byte-for-byte from originals',tag,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tag');a=p.parse_args();run(a.workspace,a.tag)
