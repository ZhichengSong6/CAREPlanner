"""Named historical failed-capture compression, preserving all frozen input paths.

Full1ms and event streams are losslessly archived as conservative supersets of
the required +/-5s clips. No sample is dropped, and JSON/CSV metadata stays in
place. Only single-link binary streams outside all prior paper/replay inputs
can be replaced by a verified archive. This is not general disk cleanup.
"""
import zipfile
from round26_common import *
ALLOWED={26:['c636rg019e1','c636etp010e1','c636etp010e1retry1'],27:['c637rg019e1','c637rg019e1retry1','c637etp010e1','c637etp010e1retry1','c637etp010e1retry2']}

def protection():
    protected={};inodes=set()
    for manifest in [R26/'PKG/v0/manifest.json',R28/'PKG/v1/manifest.json',R28/'ETP/replay/result_v13.json']:
        value=json.loads(manifest.read_text())
        for row in value.get('inputs',[]):
            p=Path(row['file'])
            if not p.is_file()or sha(p)!=row['sha256']:raise RuntimeError('Historical frozen input missing/different: '+str(p))
            protected[str(p.resolve())]=row['sha256'];st=p.stat();inodes.add((st.st_dev,st.st_ino))
    return protected,inodes

def run():
    if not json.loads((OUT/'qualification/RH_GEN.json').read_text())['qualified']:raise RuntimeError('R-GEN not passed')
    if not json.loads((OUT/'P2/EtP_summary.json').read_text())['qualified']:raise RuntimeError('EtP must qualify before old failed-capture compression')
    protected,inodes=protection();reports=[]
    for number,tags in ALLOWED.items():
        for tag in tags:
            folder=STUDY/('viscdf_round'+str(number))/'windows'/tag
            if not folder.exists():continue
            destination=OUT/'minimum_history'/('round'+str(number))/tag;destination.mkdir(parents=True,exist_ok=True)
            receipt=destination/'receipt.json'
            if receipt.exists():reports.append(json.loads(receipt.read_text()));continue
            rows=[];kept=[]
            for p in sorted(folder.rglob('*')):
                if not p.is_file()or p.is_symlink():continue
                st=p.stat();is_stream=p.suffix in('.bin','.lz4blocks','.dblocks')
                if not is_stream:continue
                if str(p.resolve())in protected or(st.st_dev,st.st_ino)in inodes or st.st_nlink!=1:
                    kept.append(dict(file=str(p),reason='Frozen paper/replay input or unowned hardlink aliases; original bytes/path preserved',bytes=st.st_size));continue
                rows.append(dict(file=str(p),member=str(p.relative_to(folder)),sha256=sha(p),bytes=st.st_size,mtime_ns=st.st_mtime_ns,allocated=st.st_blocks*512))
            archive=destination/'physical_and_event_streams.zip'
            with zipfile.ZipFile(archive,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6)as z:
                for r in rows:z.write(r['file'],r['member'])
                z.writestr('manifest.json',json.dumps(dict(rows=rows,all_samples_retained=True,entire_1ms_pre_post_stream=True,event_clip_scope='Entire original streams, a conservative superset of all event +/-5s intervals; no resampling or clipping')))
            with zipfile.ZipFile(archive)as z:
                if z.testzip()is not None:raise RuntimeError('Historical stream archive CRC failure')
                for r in rows:
                    if hashlib.sha256(z.read(r['member'])).hexdigest()!=r['sha256']:raise RuntimeError('Historical stream differs after decode')
            for r in rows:
                p=Path(r['file']);st=p.stat()
                if(st.st_size,st.st_mtime_ns)!=(r['bytes'],r['mtime_ns'])or sha(p)!=r['sha256']:raise RuntimeError('Historical source changed before compression commit')
            for file,h in protected.items():
                if sha(file)!=h:raise RuntimeError('Protected historical input changed before compression commit')
            original=sum(r['bytes']for r in rows);benefit=original-archive.stat().st_size
            value=dict(round=number,tag=tag,archive=str(archive),archive_sha256=sha(archive),rows=rows,protected_streams_kept=kept,original_stream_bytes=original,archive_bytes=archive.stat().st_size,bytes_saved=max(0,benefit),logical_data_deleted=False,original_metadata_unchanged=True,all_1ms_pre_post_samples_and_full_event_streams_retained=True,protected_inputs=len(protected),completed=False)
            save(destination/'before_commit.json',value)
            if rows and benefit>0:
                for r in rows:Path(r['file']).unlink()
            else:value.update(bytes_saved=0,source_files_kept='No positive storage benefit')
            value.update(completed=True,wall_ns=time.time_ns());save(receipt,value);reports.append(value)
    for file,h in protected.items():
        if sha(file)!=h:raise RuntimeError('Protected historical input changed after compression')
    save(OUT/'minimum_history/summary.json',dict(rows=reports,bytes_saved=sum(r['bytes_saved']for r in reports),all_protected_input_SHA_unchanged=True,only_explicitly_named_historical_captures=True,raw_event_intervals_retained_as_full_stream_supersets=True))
    from static29 import run as static
    static()
    print('NAMED_HISTORY_COMPRESSION',len(reports),'saved_GB',sum(r['bytes_saved']for r in reports)/1e9,flush=True)
if __name__=='__main__':run()
