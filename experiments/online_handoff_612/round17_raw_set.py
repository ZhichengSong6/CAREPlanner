"""One immutable native ZIP plus a small supplement; never discard unique raw bytes."""
import argparse,hashlib,os
from pathlib import Path
from zipfile import ZipFile,ZIP_DEFLATED
from round17_protocol import stage,sha
from run_round8_regression import load,save


def member_sha(z,name):
    h=hashlib.sha256()
    with z.open(name) as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def link_native(archive,dest):
    target=dest/'native_original.zip'
    if not target.exists():os.link(archive,target)
    if sha(target)!=sha(archive):raise ValueError('Retained native archive differs')
    return target


def convert(root):
    for file in sorted((stage(root)/'retained').glob('*/manifest.json')):
        m=load(file);dest=file.parent;tag=dest.name
        if m.get('raw_package_mode')=='native_plus_supplement':continue
        source=next((root/'.runtime_tmp'/tag/'baseline/fixed/runtime').glob('*live_'+tag+'.zip'))
        old=dest/'minimal_raw.zip'
        if sha(source)!=m['source_archive_sha256'] or sha(old)!=m['minimal_raw_zip_sha256']:raise ValueError('Raw identity changed before dedup')
        native=link_native(source,dest);temporary=dest/'supplement.tmp';removed=[]
        with ZipFile(native) as original,ZipFile(old) as previous,ZipFile(temporary,'w',ZIP_DEFLATED,compresslevel=6) as target:
            names=set(original.namelist())
            for info in previous.infolist():
                name=info.filename
                if name in names:
                    peer=original.getinfo(name)
                    digest=member_sha(previous,name)
                    if peer.file_size!=info.file_size or member_sha(original,name)!=digest:raise ValueError('A supposedly duplicated raw member differs')
                    removed.append(dict(member=name,bytes=info.file_size,sha256=digest))
                else:target.writestr(name,previous.read(name))
        with ZipFile(temporary) as z:
            if z.testzip() is not None:raise ValueError('Supplement CRC mismatch')
        os.replace(temporary,old)
        m.update(raw_package_mode='native_plus_supplement',native_raw_zip_name=native.name,native_raw_zip_bytes=native.stat().st_size,
            native_raw_zip_sha256=sha(native),minimal_raw_zip_bytes=old.stat().st_size,minimal_raw_zip_sha256=sha(old),
            minimal_raw_total_bytes=native.stat().st_size+old.stat().st_size,raw_set_self_contained=True,
            deduplicated_raw_members=removed,logical_raw_data_deleted=False,
            retained_native_uses_hardlink=True,unique_source_zip_not_removed=True)
        save(file,m);print(tag,'retained native',native.stat().st_size,'supplement',old.stat().st_size,'duplicate members',len(removed),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);convert(p.parse_args().workspace)
