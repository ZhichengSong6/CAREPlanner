"""Remove verified identical expanded copies; compressed original inputs remain intact."""
import argparse,hashlib,os
from pathlib import Path
from zipfile import ZipFile
from round17_protocol import stage,sha
from run_round8_regression import load,save


def matching_member(file,archive,member):
    file,archive=Path(file),Path(archive)
    if not file.is_file() or not archive.is_file():raise ValueError('Both duplicate and retained original must exist')
    expected=sha(file);h=hashlib.sha256();size=0
    with ZipFile(archive) as z:
        info=z.getinfo(member)
        if info.file_size!=file.stat().st_size:raise ValueError('Different byte count: preserve both')
        with z.open(info) as stream:
            for block in iter(lambda:stream.read(8<<20),b''):h.update(block);size+=len(block)
    if h.hexdigest()!=expected:raise ValueError('Different raw bytes: preserve both')
    return dict(member=member,raw_sha256=expected,bytes=size,retained_archive_sha256=sha(archive))


def matching_streams(directory,archive):
    """Verify every candidate before the caller removes any expanded stream."""
    directory=Path(directory).resolve();checked=[]
    with ZipFile(archive) as z:
        for info in z.infolist():
            if info.is_dir() or not info.filename.startswith('run/'):continue
            file=directory/info.filename
            if file.suffix not in ('.csv','.json','.jsonl','.tsv','.txt') or not file.is_file():continue
            file.resolve().relative_to(directory/'run')
            expected=sha(file);h=hashlib.sha256();size=0
            with z.open(info) as stream:
                for block in iter(lambda:stream.read(1<<20),b''):h.update(block);size+=len(block)
            if size!=file.stat().st_size or h.hexdigest()!=expected:
                raise ValueError('Expanded raw stream differs: preserve all candidates')
            checked.append((file,dict(member=info.filename,raw_sha256=expected,bytes=size)))
    return checked


def run(root):
    out=stage(root);log=out/'retained/identical_expanded_copies_removed.json'
    records=load(log) if log.exists() else [];done={r['removed_path'] for r in records}
    for receipt in sorted((root/'.runtime_tmp').glob('c627*/baseline/runs/c627*.json')):
        case=receipt.parents[2];tag=case.name
        cleanup=case/'supervisor.cleanup.json'
        if not cleanup.exists() or load(cleanup).get('remaining'):continue
        rec=load(receipt);result=rec.get('result',{})
        if not result.get('archive_sha256'):continue
        rt=case/'baseline/fixed/runtime';archives=list(rt.glob('*live_'+tag+'.zip'))
        if len(archives)!=1:continue
        archive=archives[0]
        bases=list((rt/'outputs/c5_5_vbc_gcdf_regime').glob('phase_e_goal*'))
        candidates=[b/'run/geometry_observations.bag' for b in bases if (b/'run/geometry_observations.bag').exists()]
        streams=os.environ.get('CARE_DEDUPLICATE_RETAINED_STREAMS')=='true'
        if not candidates and not streams:continue
        if sha(archive)!=result['archive_sha256']:raise ValueError('Source archive differs from native receipt: '+tag)
        if streams:
            for base in bases:
                for file,checked in matching_streams(base,archive):
                    if str(file) in done:continue
                    row=dict(checked,tag=tag,removed_path=str(file),retained_archive=str(archive),
                        retained_archive_sha256=result['archive_sha256'],logical_raw_data_deleted=False,
                        expanded_duplicate_only=True,reason='Same original native ZIP member verified byte for byte; unique inputs retained')
                    file.unlink();records.append(row);save(log,records)
        member='run/geometry_observations.bag'
        for file in candidates:
            if str(file) in done:continue
            checked=matching_member(file,archive,member)
            row=dict(checked,tag=tag,removed_path=str(file),retained_archive=str(archive),
                logical_raw_data_deleted=False,expanded_duplicate_only=True,
                reason='Retained full original ZIP contains byte-identical source member; no new archive made or moved; unfinished derivations use this same retained input')
            file.unlink();records.append(row);save(log,records);print(tag,'freed duplicate bytes',checked['bytes'],flush=True)
    return records

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
