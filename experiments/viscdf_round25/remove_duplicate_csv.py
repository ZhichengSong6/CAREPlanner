"""Archive-backed native-text cleanup; original ZIP bytes remain intact.

Keep all CSVs directly needed by current qualification/score/causal bindings.
Every removed extraction is byte-verified against a retained ZIP member.
"""
import hashlib,json,os,sys,time,zipfile
from runtime_common import *
KEEP={'candidate_vbc_summary.csv','execution_vbc_summary.csv','candidate_vbc_protocol_status.csv','verification_outcome.csv','tracker_summary.csv','regime_summary.csv'}

def run(tags=None):
    chosen=set(tags or []);groups={}
    candidates=[]
    for area in('outputs','logs'):
        for extension in('csv','log','jsonl'):
            candidates.extend((ROOT/'.runtime_tmp').glob('c6*/baseline/fixed/runtime/'+area+'/c5_5_vbc_gcdf_regime/*/run/*.'+extension))
    for p in candidates:
        tag=p.relative_to(ROOT/'.runtime_tmp').parts[0]
        if p.name in KEEP or (chosen and tag not in chosen) or not p.is_file() or p.is_symlink():continue
        groups.setdefault(tag,[]).append(p)
    top=sorted([dict(tag=t,bytes=sum(p.stat().st_size for p in ps),directory=str(ps[0].parent)) for t,ps in groups.items()],key=lambda r:r['bytes'],reverse=True)[:15]
    save(OUT/'disk/duplicate_csv_top15.json',dict(directories=top))
    for r in top:print('CSV TOP15',round(r['bytes']/1e9,6),r['tag'],flush=True)
    registry=OUT/'disk/duplicate_csv.jsonl';count=total=0;distinct_logs=[]
    for tag,paths in sorted(groups.items()):
        private=ROOT/'.runtime_tmp'/tag;rt=private/'baseline/fixed/runtime'
        options=[*rt.glob('*live_'+tag+'.zip'),OUT/'windows'/tag/'native_original.zip',OUT/'current_retention'/tag/'native_text.zip',OUT/'retention_staging'/tag/'native_text.zip']
        # Completed historical windows already have the same verified native
        # text members in their retained packet. Only redundant extractions
        # are removed; protected original ZIPs and every archive stay intact.
        for root in(R22,R23,R24):
            options.extend([root/'windows'/tag/'native_original.zip',root/'current_retention'/tag/'native_text.zip'])
        options.append(OUT/'retention/old_AV/current_retention'/tag/'native_text.zip')
        archive=next((p for p in options if p.is_file()),None)
        if archive is None:continue
        identity=sha(archive)
        with zipfile.ZipFile(archive) as z:
            for p in paths:
                names=[n for n in z.namelist() if n.endswith('/'+p.name)]
                if len(names)!=1:continue
                member=names[0];size=p.stat().st_size
                if z.getinfo(member).file_size!=size:
                    if p.suffix!='.csv':
                        distinct_logs.append(dict(file=str(p),bytes=size,archive_member_bytes=z.getinfo(member).file_size,
                            archive=str(archive),member=member,reason='Distinct native log snapshot; preserved completely, not a duplicate.'))
                        continue
                    raise RuntimeError('CSV archive member length differs '+str(p))
                h=hashlib.sha256()
                with z.open(member) as stream:
                    for b in iter(lambda:stream.read(1<<20),b''):h.update(b)
                digest=sha(p)
                if h.hexdigest()!=digest:
                    if p.suffix!='.csv':
                        distinct_logs.append(dict(file=str(p),bytes=size,sha256=digest,archive=str(archive),member=member,
                            archive_member_sha256=h.hexdigest(),reason='Distinct native log content; preserved completely, not a duplicate.'))
                        continue
                    raise RuntimeError('CSV bytes differ '+str(p))
                row=dict(tag=tag,file=str(p),bytes=size,sha256=digest,retained_archive=str(archive),retained_archive_sha256=identity,member=member,unique_information_deleted=False,irreversible=False,wall_ns=time.time_ns())
                with registry.open('a') as f:f.write(json.dumps(row)+'\n');f.flush();os.fsync(f.fileno())
                p.unlink();count+=1;total+=size
        print('Verified duplicate native-text cleanup',tag,flush=True)
    save(OUT/'disk'/('duplicate_csv_batch_'+str(time.time_ns())+'.json'),dict(files=count,logical_bytes=total,registry=str(registry),
        distinct_log_snapshots_preserved=distinct_logs,unique_information_deleted=False))
    print('Duplicate native-text copies',count,'logical GB',total/1e9,flush=True)

if __name__=='__main__':
    with allocation('verified native ZIP-backed duplicate CSV cleanup'):run(sys.argv[1:])
