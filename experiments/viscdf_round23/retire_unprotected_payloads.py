"""Budget retirement of explicit old WLV/round15+21 contact payloads only."""
import json
import subprocess
import time
from common import STUDY, OUT, sha, save

def run():
    receipt=OUT/'disk/unprotected_payload_retirement.json'
    if receipt.exists():raise RuntimeError('Retirement already recorded')
    scan=subprocess.run(['du','-x','-B1','--max-depth=2',str(STUDY)],capture_output=True,text=True,check=True)
    sizes=sorted([(int(l.split('\t',1)[0]),l.split('\t',1)[1]) for l in scan.stdout.splitlines()],reverse=True)
    save(OUT/'disk/top15_before_payload_retirement.json',dict(wall_ns=time.time_ns(),
        rows=[dict(bytes=n,path=p) for n,p in sizes[:15]]))
    roots=[];targets=[]
    for r in (15,21):
        root=STUDY/('612_round'+str(r))/'contacts';roots.append(root)
        targets += list(root.rglob('*.pbstream'))
    for group in ('retained','snapshots'):
        for root in sorted((STUDY/'612_round19'/group).glob('*wlv*')):
            roots.append(root)
            targets += [p for p in root.rglob('*') if p.is_file() and p.suffix in ('.zip','.dblocks','.bin','.bag')]
    for root in sorted((STUDY/'612_round20/snapshots').glob('c630sold*')):
        assert 'xd' not in root.name.lower() and 'xg' not in root.name.lower()
        roots.append(root);targets+=list(root.rglob('*.dblocks'))
    rows=[dict(path=str(p),bytes=p.stat().st_size,allocated_bytes=p.stat().st_blocks*512,sha256=sha(p)) for p in sorted(set(targets))]
    for row in rows:
        if any(v in row['path'].lower() for v in ('/viscdf_round22/','/viscdf_round23/','xg','xd')):raise RuntimeError('Protected path in retirement plan')
    document=dict(wall_ns=time.time_ns(),roots=[str(r) for r in roots],files=rows,
        logical_bytes=sum(r['bytes'] for r in rows),irreversible=True,applied=False,
        protected='All XG/XD ZIP and decision records, round22 six F0, D1/D2, model weights, frozen source/builds, calibration/pool libraries and all old JSON/CSV summaries')
    save(OUT/'disk/unprotected_payload_retirement_plan.json',document)
    from pathlib import Path
    for row in rows:Path(row['path']).unlink()
    document.update(applied=True,completed_wall_ns=time.time_ns());save(receipt,document)
    print(json.dumps(dict(files=len(rows),logical_bytes=document['logical_bytes'])))

if __name__=='__main__':run()
