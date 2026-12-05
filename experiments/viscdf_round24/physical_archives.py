"""SHA-verified temporary restore of byte-identical old physical archives."""
import atexit,gzip,json,os
from round24_common import *
RESTORES=[]

def source(path):
    path=Path(path)
    if path.exists():return path
    zipped=Path(str(path)+'.gz');registry=OUT/'disk/trial_stream_archives.json'
    records=json.loads(registry.read_text())['rows']if registry.exists()else{}
    if str(path)not in records and str(path.resolve())in records:
        path=path.resolve();zipped=Path(str(path)+'.gz')
    if str(path)in records:r=records[str(path)]
    else:
        receipt=OUT/'disk/old_physics_receipts'/(path.parent.name+'.json');r=json.loads(receipt.read_text())
    if str(path)!=r['source'] or sha(zipped)!=r['compressed_sha256']:raise RuntimeError('Unattested physical archive')
    output=TMP/'physical_restore'/(r['source_sha256']+'.bin');output.parent.mkdir(exist_ok=True)
    if not output.exists():
        live=json.loads((DISK/'live.json').read_text())
        if live['project_upper_bytes']+r['source_bytes']>92_000_000_000:raise RuntimeError('Physical restore exceeds pause threshold')
        temporary=Path(str(output)+'.new')
        with gzip.open(zipped,'rb') as a,temporary.open('wb') as b:
            for chunk in iter(lambda:a.read(4<<20),b''):b.write(chunk)
            b.flush();os.fsync(b.fileno())
        os.replace(temporary,output)
    if output.stat().st_size!=r['source_bytes'] or sha(output)!=r['source_sha256']:raise RuntimeError('Restored physical bytes differ')
    RESTORES.append((output,r));return output

@atexit.register
def cleanup():
    rows=[]
    for p,r in RESTORES:
        if p.exists() and sha(p)==r['source_sha256']:
            p.unlink();rows.append(dict(path=str(p),sha256=r['source_sha256'],restorable_from=r['destination']))
    if rows:save(OUT/'disk'/('physical_restore_duplicates_'+str(time.time_ns())+'.json'),dict(rows=rows,unique_information_deleted=False))
