"""Directly delete only old reported WF/WFC copies identical to retained originals."""
import argparse,hashlib
from pathlib import Path
from zipfile import ZipFile
from round19_protocol import stage
from project_storage_budget import project_bytes,record
from run_round8_regression import STUDY,load,save,digest

def stream_sha(stream):
    h=hashlib.sha256()
    while True:
        block=stream.read(1<<20)
        if not block:break
        h.update(block)
    return h.hexdigest()

def run(root):
    out=stage(root)/'disk';before=project_bytes(root);rows=[]
    for folder in sorted((root/'.runtime_tmp').glob('c627wf*')):
        if not folder.is_dir():continue
        tag=folder.name;raw=root/STUDY/'612_round17/retained'/tag/'native_original.zip'
        if not raw.is_file():continue
        original_sha=digest(raw);runtime=folder/'baseline/fixed/runtime'
        candidates=[]
        with ZipFile(raw) as archive:
            for member in archive.infolist():
                if member.is_dir() or not (member.filename.startswith('run/') or member.filename.startswith('logs/')):continue
                rel=Path(member.filename);parents=list((runtime/'outputs/c5_5_vbc_gcdf_regime').glob('*')) if rel.parts[0]=='run' else list((runtime/'logs/c5_5_vbc_gcdf_regime').glob('*'))
                for case in parents:
                    file=case/rel if rel.parts[0]=='run' else case/'run'/Path(*rel.parts[1:])
                    if file.is_file() and not file.is_symlink() and file.stat().st_size==member.file_size:candidates.append((file,member))
            for file,member in candidates:
                physical=digest(file)
                with archive.open(member) as stream:archived=stream_sha(stream)
                if physical!=archived:continue
                row=dict(path=str(file.relative_to(root)),bytes=file.stat().st_size,sha256=physical,
                         retained_native_zip=str(raw.relative_to(root)),native_zip_sha256=original_sha,member=member.filename,
                         already_reported=True,authority='Round18/19 expressly retire unused WF/WFC originals; this operation preserves all logical originals and brake streams in the existing package.')
                rows.append(row);save(out/'wf_duplicate_retirement.json',dict(before_project_bytes=before,items=rows,new_archives=0,relocated_files=0,unique_raw_deleted=False))
                file.unlink()
        print(tag,'verified duplicate copies deleted',sum(r['path'].startswith('.runtime_tmp/'+tag+'/') for r in rows),flush=True)
    after=record(root,label='round19_delete_reported_WF_duplicate_working_copies')
    result=dict(before_project_bytes=before,after=after,deleted_files=len(rows),logical_bytes=sum(r['bytes'] for r in rows),unique_raw_deleted=False,new_archives=0,relocated_files=0)
    save(out/'wf_duplicate_retirement_result.json',result);print(result,flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
