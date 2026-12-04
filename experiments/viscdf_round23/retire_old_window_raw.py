"""Retire authorized unprotected old-window raw bundles; preserve summaries.

Explicit cohorts exclude XG (round19), XD (round20), all round22 and D1/D2.
Calibration and P2/pool data are outside this allowlist and remain untouched.
"""
import gzip
import json
import shutil
import subprocess
import time
from common import ROOT, STUDY, OUT, sha, save

def run():
    folder=OUT/'disk';record=folder/'old_window_raw_retirement.json'
    if record.exists():raise RuntimeError('Retirement already recorded')
    chosen=[]
    for roundno in (17,18):
        retained=STUDY/('612_round'+str(roundno))/'retained'
        for p in sorted(retained.iterdir()):
            if p.is_dir() and p.name!='c628epd014e1':chosen.append(p)
    # Preserve every XD window; only the old LV3 group is retired here.
    chosen += sorted((STUDY/'612_round20/retained').glob('c630soldwlv3*'))
    audit=subprocess.run(['du','-x','-B1','--max-depth=2',str(STUDY)],capture_output=True,text=True,check=True)
    sizes=sorted([(int(l.split('\t',1)[0]),l.split('\t',1)[1]) for l in audit.stdout.splitlines()],reverse=True)
    save(folder/'largest_study_15_before_raw_retirement.json',dict(wall_ns=time.time_ns(),
        rows=[dict(bytes=n,path=p) for n,p in sizes[:15]]))
    rows=[];keep=[];suffixes={'.bag','.npz','.bin','.dblocks','.zip','.log'}
    for root in chosen:
        assert root.parent.name=='retained' and root.name.startswith(('c627','c628','c630soldwlv3'))
        for p in sorted(root.rglob('*')):
            if not p.is_file() or p.is_symlink() or p.suffix not in suffixes:continue
            # Mesh weights and all textual decision/identity/summary artifacts
            # remain at their original paths. Only raw/log payloads are retired.
            st=p.stat();rows.append(dict(path=str(p),sha256=sha(p),bytes=st.st_size,
                allocated_bytes=st.st_blocks*512,inode=st.st_ino,nlink=st.st_nlink))
    plan=dict(roots=[str(p) for p in chosen],files=len(rows),
        logical_bytes=sum(r['bytes'] for r in rows),irreversible=True,
        retained='All CSV/JSON identity and summary files; all calibration, P2, XG/XD, D1/D2, round22 and weights',
        applied=False,wall_ns=time.time_ns())
    save(folder/'old_window_raw_retirement_plan.json',plan)
    with gzip.open(folder/'old_window_raw_retirement_files.jsonl.gz','wt') as f:
        for row in rows:f.write(json.dumps(row)+'\n')
    for row in rows:
        p=ROOT/row['path']
        # Entries are absolute; confinement was checked by the explicit roots.
        if p.is_file():p.unlink()
    plan.update(applied=True,completed_wall_ns=time.time_ns());save(record,plan)
    print(json.dumps(dict(files=len(rows),logical_bytes=plan['logical_bytes'],roots=len(chosen))))

if __name__=='__main__':run()
