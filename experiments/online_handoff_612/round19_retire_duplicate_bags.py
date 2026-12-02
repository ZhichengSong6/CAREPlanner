"""Delete unpacked copies only after byte verification against existing protected raw ZIPs."""
import argparse,hashlib
from pathlib import Path
from zipfile import ZipFile
from round19_protocol import stage,KEEP
from run_round8_regression import STUDY,load,save,digest
from project_storage_budget import project_bytes,record

def run(root,tags):
    import time,shutil
    out=stage(root)/'disk';rows=[];before=project_bytes(root)
    for name in ('unpacked_duplicate_bags.json','unpacked_duplicate_bags_result.json'):
        old=out/name
        if old.exists():shutil.copy2(old,out/(old.stem+'_'+str(time.time_ns())+'.json'))
    for tag in tags:
        runtime=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';archives=list(runtime.glob('*live_'+tag+'.zip'))
        if len(archives)!=1:continue
        archive=archives[0];old=root/STUDY/('612_round'+str(int(tag[2:4])-10));manifest=old/'retained'/tag/'manifest.json'
        receipt=load(manifest) if manifest.exists() else dict(source_archive_sha256=digest(archive))
        if digest(archive)!=receipt['source_archive_sha256']:raise ValueError('Protected original ZIP differs: '+tag)
        copies=list((runtime/'outputs/c5_5_vbc_gcdf_regime').glob('*/run/geometry_observations.bag'))
        for file in copies:
            physical=digest(file);h=hashlib.sha256()
            with ZipFile(archive) as z:
                with z.open('run/geometry_observations.bag') as stream:
                    while True:
                        data=stream.read(1<<20)
                        if not data:break
                        h.update(data)
            if physical!=h.hexdigest():raise ValueError('Unpacked bag differs from retained byte-exact original: '+tag)
            rows.append(dict(tag=tag,path=str(file.relative_to(root)),bytes=file.stat().st_size,sha256=physical,
                protected_original_zip=str(archive.relative_to(root)),protected_original_zip_sha256=receipt['source_archive_sha256'],
                member='run/geometry_observations.bag',all_serialized_raw_bytes_retained=True,new_archives=0,relocations=0))
            save(out/'unpacked_duplicate_bags.json',dict(before_project_bytes=before,items=rows,unique_raw_deleted=False))
            file.unlink();print(tag,'directly deleted byte-identical unpacked bag copy',rows[-1]['bytes'],'B',flush=True)
    after=record(root,label='round19_direct_delete_verified_unpacked_duplicates')
    save(out/'unpacked_duplicate_bags_result.json',dict(before_project_bytes=before,after=after,files=len(rows),logical_bytes=sum(r['bytes'] for r in rows),unique_raw_deleted=False,new_archives=0,relocations=0))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('tags',nargs='*');a=p.parse_args();run(a.workspace,a.tags or KEEP)
