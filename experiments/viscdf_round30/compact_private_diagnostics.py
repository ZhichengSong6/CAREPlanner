"""Verified normal-only diagnostic retention, no model or experiment.

Private full map-query receipts remain recoverable byte for byte in a ZIP.
Unneeded callback-lock debug traces are retired irreversibly only after the
paper replay. No anomalous window, source/binary/weight or actual audit journal
is eligible. D3/D4/emitter inputs remain in their verified paper package.
"""
import zipfile
from round26_common import *


def compact(round_number,tag):
    from paper_bundle import root_for,package_path,PROTECTED25
    root=root_for(round_number);folder=root/'windows'/tag
    if not(folder/'paper_retirement.json').exists():raise RuntimeError('Paper retirement has not passed')
    if any((folder/n).exists()for n in('diagnostic_abort.json','recording_anomaly.json','postprocessing_failure.json'))or(root/'ST/marker_moves'/(tag+'.json')).exists():raise RuntimeError('Keep anomalous raw')
    if round_number==25 and tag in PROTECTED25:raise RuntimeError('Keep protected historical raw')
    result=json.loads((folder/'result.json').read_text());qualified=json.loads((folder/'record_qualification.json').read_text())
    if not result['valid']or not result['safety_pass']or not qualified['qualified']:raise RuntimeError('Safe qualified normal only')
    if not result['reached']and not json.loads((root/'failure_causes'/(tag+'.json')).read_text()).get('checked'):raise RuntimeError('Unreached cause not checked')
    packet=package_path(round_number,tag);proof=json.loads(packet.with_suffix('.replay.json').read_text())
    if not proof['passed']or proof['package_sha256']!=sha(packet):raise RuntimeError('Verified paper packet missing')
    history=OUT/'implementation_history'/(proof['source_code_sha256']+'.py')
    if not history.exists()or sha(history)!=proof['source_code_sha256']:
        from paper_bundle import __file__ as current
        if proof['source_code_sha256']!=sha(current):raise RuntimeError('Original paper replay implementation unavailable')
    private=Path(json.loads((folder/'prepared.json').read_text())['folder'])
    if private!=ROOT/'.runtime_tmp'/tag:raise RuntimeError('Private directory identity changed')
    runtime=private/'baseline/fixed/runtime'
    from host_control import process
    for path in Path('/proc').glob('[0-9]*'):
        p=process(int(path.name))
        if p and p['state']!='Z'and str(runtime)in p['cmdline']:raise RuntimeError('Private runtime is still active')
    destination=OUT/'private_diagnostics'/('round%d'%round_number);destination.mkdir(parents=True,exist_ok=True)
    receipt=destination/(tag+'.json')
    if receipt.exists():
        old=json.loads(receipt.read_text())
        if not old['completed']:raise RuntimeError('Incomplete diagnostic compaction needs review')
        return old
    sources=sorted(p for p in(private/'receipts').rglob('*')if p.is_file()and not p.is_symlink())
    files=[dict(file=str(p),member=str(p.relative_to(private)),sha256=sha(p),bytes=p.stat().st_size,allocated_bytes=p.stat().st_blocks*512)for p in sources]
    archive=destination/(tag+'.zip');temp=archive.with_suffix('.new')
    with zipfile.ZipFile(temp,'x',compression=zipfile.ZIP_DEFLATED,compresslevel=9)as z:
        for row in files:z.write(row['file'],row['member'])
    with zipfile.ZipFile(temp)as z:
        if set(z.namelist())!={r['member']for r in files}:raise RuntimeError('Diagnostic archive inventory differs')
        for row in files:
            if hashlib.sha256(z.read(row['member'])).hexdigest()!=row['sha256']or sha(row['file'])!=row['sha256']:
                raise RuntimeError('Diagnostic archive lost original bytes')
    os.replace(temp,archive)
    debug=Path(result['raw_run_directory']).parent/'ground_timeline.jsonl'
    deleted=[]
    if debug.exists():deleted=[dict(file=str(debug),sha256=sha(debug),bytes=debug.stat().st_size,allocated_bytes=debug.stat().st_blocks*512)]
    value=dict(tag=tag,round=round_number,completed=False,paper_package_sha256=sha(packet),
        receipt_sources=files,archive=str(archive),archive_sha256=sha(archive),archive_bytes=archive.stat().st_size,
        map_query_receipts_lossless=True,debug_trace_irreversibly_retired=deleted,
        scope='Only inactive already-paper-retired normal windows. Private full map-query receipt bytes retained in verifiedZIP. The callback-lock wall/CPU debug trace is unnecessary for the registered paper statistics and cannot be restored. No raw sensor-write, D3/D4, emitter journal, model, native source or weight is deleted here.')
    save(receipt,value)
    for row in files+deleted:
        p=Path(row['file'])
        if sha(p)!=row['sha256']:raise RuntimeError('Original diagnostic changed before unlink')
        p.unlink()
    value.update(completed=True,released_allocated_bytes=sum(r['allocated_bytes']for r in files+deleted)-archive.stat().st_blocks*512)
    save(receipt,value);print('Normal private diagnostic retention',tag,'released_MB',round(value['released_allocated_bytes']/1e6,3),'query_receipts_lossless',flush=True)
    return value


if __name__=='__main__':
    import argparse
    from host_control import paused_GEN
    p=argparse.ArgumentParser();p.add_argument('round',type=int);p.add_argument('tag');a=p.parse_args()
    with paused_GEN('Normal verified private diagnostics retention; no task starts'):
        with allocation('Private diagnostic retention'):compact(a.round,a.tag)
