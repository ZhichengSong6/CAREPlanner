"""Remove only stopped-worker restore copies backed by verified source archives."""
import re
from round25_common import *

def run():
    registry=json.loads((R24/'disk/trial_stream_archives.json').read_text())['rows']
    bysha={r['source_sha256']:r for r in registry.values()};rows=[];archives={}
    base=TMP/'TB_D2_workers'
    for p in base.glob('*/physical_restore/*'):
        if p.is_symlink()or not p.is_file():raise RuntimeError('Unexpected restore entry')
        if not re.fullmatch('[0-9a-f]{64}\\.(bin|new)',p.name):raise RuntimeError('Unregistered restore name')
        digest=p.stem
        if digest not in bysha:raise RuntimeError('Unknown immutable source identity')
        original=bysha[digest];archive=Path(original['destination'])
        if str(archive)not in archives:
            if sha(archive)!=original['compressed_sha256']:raise RuntimeError('Retained source archive changed')
            archives[str(archive)]=original['compressed_sha256']
        got=sha(p);size=p.stat().st_size
        if p.suffix=='.bin'and(got!=digest or size!=original['source_bytes']):raise RuntimeError('Restored complete copy differs')
        rows.append(dict(file=str(p),bytes=size,sha256=got,complete_copy=p.suffix=='.bin',retained_archive=str(archive),
                         original_sha256=digest,archive_sha256=original['compressed_sha256']))
    receipt=OUT/'disk'/('restored_worker_cleanup_'+str(time.time_ns())+'.json')
    save(receipt,dict(rows=rows,completed=False,unique_information_deleted=False))
    for row in rows:Path(row['file']).unlink()
    save(receipt,dict(rows=rows,completed=True,unique_information_deleted=False,bytes_released=sum(r['bytes']for r in rows)))
    print('Verified stopped-worker restore duplicates removed',sum(r['bytes']for r in rows)/1e9,'GB',flush=True)

if __name__=='__main__':
    with allocation('Remove stopped-worker verified restored trial duplicates'):run()
