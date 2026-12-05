"""Remove only byte-verified extraction duplicates of a retained full ZIP."""
import hashlib,json,os,sys,zipfile
from round24_common import *

def run(tag):
    folder=OUT/'windows'/tag
    if not (folder/'launch_return.json').exists():raise RuntimeError('Recording still active')
    private=Path(json.loads((folder/'prepared.json').read_text())['folder'])
    original=next((private/'baseline/fixed/runtime').glob('*live_'+tag+'.zip'))
    retained=folder/'native_original.zip'
    if not retained.exists():os.link(original,retained)
    identity=sha(retained)
    if sha(original)!=identity:raise RuntimeError('Retained ZIP differs')
    rows=[]
    with zipfile.ZipFile(retained) as z:
        member=next(n for n in z.namelist() if n.endswith('geometry_observations.bag'));expected=z.getinfo(member).file_size
        h=hashlib.sha256()
        with z.open(member) as s:
            for b in iter(lambda:s.read(4<<20),b''):h.update(b)
        digest=h.hexdigest()
        for p in private.rglob('geometry_observations.bag'):
            if p.stat().st_size!=expected or sha(p)!=digest:raise RuntimeError('Unverified extraction duplicate')
            row=dict(path=str(p),bytes=expected,sha256=digest,retained_zip=str(retained),retained_zip_sha256=identity,member=member)
            save(OUT/'disk/duplicate_extractions'/(tag+'_before.json'),dict(files=rows+[row],irreversible=False,unique_information_deleted=False))
            p.unlink();rows.append(row)
    save(OUT/'disk/duplicate_extractions'/(tag+'.json'),dict(files=rows,irreversible=False,unique_information_deleted=False))
    print('Verified duplicate extracted bags removed',tag,sum(r['bytes'] for r in rows)/1e9,flush=True)

if __name__=='__main__':
    with allocation('verified archive-backed extraction duplicates'):
        for tag in sys.argv[1:]:run(tag)
