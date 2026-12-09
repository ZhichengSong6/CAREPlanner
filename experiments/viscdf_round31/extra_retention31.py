"""Losslessly archive leftover new-round raw receipts and timelines, never assets."""
import argparse,zipfile
from common31 import *

def run(apply=False):
    from smoke_retention31 import protected
    keep=protected();plans=[]
    for result_file in sorted((OUT/'windows').glob('c641*/result.json')):
        tag=result_file.parent.name;done=OUT/'compression31_extra'/tag/'completed.json'
        if done.exists():continue
        folder=OUT/'windows'/tag;result=json.loads((folder/'result.json').read_text());proof=json.loads((folder/'record_qualification.json').read_text())
        if not result['valid']or not result['safety_pass']or not proof['qualified']:continue
        completion=OUT/'compression29'/(tag+'.json')
        if not completion.exists():continue
        packed=json.loads(completion.read_text());assert packed['status']=='completed'and sha(packed['core'])==packed['core_sha256']
        assert json.loads(Path(packed['core']).with_suffix('.replay.json').read_text())['passed']
        prepared=json.loads((folder/'prepared.json').read_text());private=Path(prepared['folder']);assert private==TMP.parent/tag
        files=[]
        for root in(private/'receipts',private/'baseline/fixed/runtime/outputs',private/'baseline/fixed/runtime/logs'):
            for p in sorted(root.rglob('*')):
                if not p.is_file()or p.is_symlink()or p.absolute()in keep or p.suffix not in('.bin','.lz4blocks','.jsonl','.csv','.log','.bag'):continue
                assert under(p,private)
                files.append(dict(file=str(p),member=str(p.relative_to(private)),bytes=p.stat().st_size,sha256=sha(p)))
        if files:plans.append(dict(tag=tag,files=files,bytes=sum(r['bytes']for r in files),core_sha256=packed['core_sha256']))
    path=OUT/'compression31_extra'/('plan_'+str(time.time_ns())+'.json');save(path,dict(wall_ns=time.time_ns(),apply=apply,rows=plans,logical_bytes=sum(r['bytes']for r in plans),protected_path_count=len(keep),existing_rounds_not_touched=True,only_new_raw_not_deployment_assets=True))
    print('EXTRA_NEW_RAW_PLAN',len(plans),sum(r['bytes']for r in plans)/1e9,'GB',sha(path),flush=True)
    if not apply:return
    for row in plans:
        tag=row['tag'];dest=OUT/'compression31_extra'/tag;dest.mkdir(parents=True,exist_ok=True);audit=OUT/'decision_audit'/tag;audit.mkdir(parents=True,exist_ok=True);packet=audit/'additional_original_raw.zip';assert not packet.exists()
        with zipfile.ZipFile(packet,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6)as z:
            for r in row['files']:z.write(r['file'],r['member'])
        digest=sha(packet);total=sum(p.stat().st_size for p in audit.iterdir()if p.is_file())
        diagnostic=audit/'full_maps_preservation.json';limit=200000000 if diagnostic.exists()and json.loads(diagnostic.read_text()).get('qualified')and json.loads(diagnostic.read_text()).get('diagnostic_scope')else 50000000
        assert total<=limit,'Retain raw if total audit would exceed its registered normal/diagnostic cap'
        with zipfile.ZipFile(packet)as z:
            for r in row['files']:assert hashlib.sha256(z.read(r['member'])).hexdigest()==r['sha256']
        save(dest/'verified.json',dict(wall_ns=time.time_ns(),plan=str(path),plan_sha256=sha(path),core_sha256=row['core_sha256'],archive=str(packet),archive_sha256=digest,archive_bytes=packet.stat().st_size,total_audit_bytes=total,files=row['files'],all_bytes_verified=True))
        for r in row['files']:
            p=Path(r['file']);assert p.absolute()not in keep and sha(p)==r['sha256'];p.unlink();append(dest/'retired.jsonl',dict(file=str(p),sha256=r['sha256'],bytes=r['bytes'],member=r['member'],archive_sha256=digest))
        assert sha(packet)==digest
        save(dest/'completed.json',dict(qualified=True,wall_ns=time.time_ns(),raw_logical_bytes=row['bytes'],archive_bytes=packet.stat().st_size,archive_sha256=digest,total_audit_bytes=total,core_sha256_unchanged=row['core_sha256'],only_current_round_raw=True,protected_inputs_and_deployment_assets_unchanged=True))
        print('EXTRA_NEW_RAW_PACKED',tag,row['bytes']/1e6,packet.stat().st_size/1e6,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--apply',action='store_true');a=p.parse_args();run(a.apply)
