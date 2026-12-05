"""Retire obsolete pre-round22 native bags outside the explicit retention list.

Every non-bag ZIP member survives byte-for-byte in a verified text archive.
This irreversibly removes the old bag payload/container, never described as
lossless compression. Protected XG/XD, all round22+, D1/D2/models and stops are
excluded. This runs only under the host allocation between simulator sessions.
"""
import hashlib,json,os,sys,time,zipfile
from round24_common import *

def run(apply=False):
    files=[]
    for p in (ROOT/'.runtime_tmp').glob('c6*/baseline/fixed/runtime/CAREPlanner_C5_RESULT_*live_c6*.zip'):
        tag=p.relative_to(ROOT/'.runtime_tmp').parts[0]
        if not tag[:4].isdigit() and not tag.startswith('c6'):continue
        if any(x in tag.lower() for x in ('xg','xd')):continue
        if not any(tag.startswith('c6'+str(n)) for n in range(12,32)):continue
        # Exact prefixes below cover rounds12..21; round22 is c632 onward.
        if tag.startswith(('c632','c633','c634')):raise RuntimeError('Protected newer task')
        if p.is_symlink() or p.stat().st_nlink!=1:raise RuntimeError('Unexpected obsolete native alias '+str(p))
        files.append(dict(file=str(p),tag=tag,bytes=p.stat().st_size,sha256=sha(p)))
    inventory=[]
    for n,p in (line.split('\t',1) for line in (TMP/'du_runtime_latest.txt').read_text().splitlines()):
        if Path(p).name in {r['tag'] for r in files}:inventory.append(dict(directory=p,bytes=int(n)))
    top=sorted(inventory,key=lambda r:r['bytes'],reverse=True)[:15]
    for r in top:print('OLD RECORDING TOP15',round(r['bytes']/1e9,6),r['directory'],flush=True)
    value=dict(files=files,top15=top,irreversible=True,unique_bag_information_removed=True,protected_XG_XD_D1_D2_round22plus_models_untouched=True,authorized='User old-round data outside required retention list; list largest directories before deletion',completed=False)
    save(OUT/'disk/older_native_retirement_plan.json',value)
    if not apply:return
    destination=OUT/'disk/older_native_text';destination.mkdir(exist_ok=True)
    stop=STUDY/'612_round21/online_stop.json';stop_sha=sha(stop)
    if stop_sha!='f584b71109a29554f3c0c8e2f444772a3acbebe9a8c4cea59914b162c2ec6b4d':raise RuntimeError('Protected stop changed')
    for r in files:
        p=Path(r['file']);text=destination/(r['tag']+'.zip')
        if sha(p)!=r['sha256']:raise RuntimeError('Old native changed')
        members=[]
        with zipfile.ZipFile(p)as source,zipfile.ZipFile(text,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=6)as target:
            for name in source.namelist():
                if name.endswith('.bag'):continue
                body=source.read(name);target.writestr(name,body);members.append(dict(member=name,sha256=hashlib.sha256(body).hexdigest()))
        with zipfile.ZipFile(text)as z:
            if any(hashlib.sha256(z.read(v['member'])).hexdigest()!=v['sha256'] for v in members):raise RuntimeError('Old native text differs')
        r.update(retained_text=str(text),retained_text_sha256=sha(text),members=members)
        save(destination/(r['tag']+'.json'),r)
        if sha(p)!=r['sha256']:raise RuntimeError('Old native changed before retirement')
        p.unlink();print('Irreversible obsolete native bag retired',r['tag'],r['bytes']/1e9,flush=True)
    if sha(stop)!=stop_sha:raise RuntimeError('Protected stop changed')
    value.update(completed=True,wall_ns=time.time_ns(),protected_stop_sha256=stop_sha)
    save(OUT/'disk/older_native_retired.json',value)

if __name__=='__main__':
    with allocation('authorized obsolete native bags outside retention list'):run('--apply'in sys.argv)
