"""Remove byte-verified scratch packing duplicates; retained ZIPs unchanged."""
import hashlib,json,os,time,zipfile
from round24_common import *

def run():
    groups={}
    for root in (ROOT/'.runtime_tmp').glob('c6*/scratch/packing'):
        files=[p for p in root.rglob('*') if p.is_file() and not p.is_symlink() and p.suffix!='.bag']
        if files:groups[root.parents[1].name]=(root,files)
    top=sorted([dict(directory=str(root),bytes=sum(p.stat().st_size for p in files)) for root,files in groups.values()],key=lambda r:r['bytes'],reverse=True)[:15]
    save(OUT/'disk/duplicate_packing_top15.json',top)
    registry=OUT/'disk/duplicate_packing.jsonl';total=count=0
    for tag,(root,files) in sorted(groups.items()):
        options=[*(ROOT/'.runtime_tmp'/tag/'baseline/fixed/runtime').glob('*live_'+tag+'.zip'),OUT/'windows'/tag/'native_original.zip',OUT/'disk/older_native_text'/(tag+'.zip'),OUT/'retention_staging'/tag/'native_text.zip',OUT/'current_retention'/tag/'native_text.zip']
        archive=next((p for p in options if p.is_file()),None)
        if archive is None:continue
        identity=sha(archive)
        with zipfile.ZipFile(archive)as z:
            for p in files:
                names=[n for n in z.namelist() if n.endswith('/'+p.name)]
                if len(names)!=1:continue
                name=names[0];size=p.stat().st_size
                if size!=z.getinfo(name).file_size:continue
                h=hashlib.sha256()
                with z.open(name)as stream:
                    for b in iter(lambda:stream.read(1<<20),b''):h.update(b)
                digest=sha(p)
                if digest!=h.hexdigest():continue
                row=dict(file=str(p),bytes=size,sha256=digest,retained_archive=str(archive),retained_archive_sha256=identity,member=name,unique_information_deleted=False,irreversible=False,wall_ns=time.time_ns())
                with registry.open('a')as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
                p.unlink();total+=size;count+=1
        print('Verified scratch packing duplicates',tag,flush=True)
    save(OUT/'disk'/('duplicate_packing_batch_'+str(time.time_ns())+'.json'),dict(files=count,logical_bytes=total,registry=str(registry),unique_information_deleted=False))
    print('Packing duplicates',count,'GB',total/1e9,flush=True)

if __name__=='__main__':
    with allocation('archive-backed scratch packing duplicate cleanup'):run()
