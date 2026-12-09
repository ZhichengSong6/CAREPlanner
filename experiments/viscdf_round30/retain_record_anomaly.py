"""Preserve an actual failed LOG review and retain every original raw input.

This is a derived-review repair, never an experiment retry or a raw retirement.
"""
import shutil,subprocess,sys
from round26_common import *

def run(tag):
    folder=OUT/'windows'/tag;history=OUT/'LOG_parser_revisions'/tag
    marker=folder/'recording_anomaly.json'
    if not marker.exists():
        old=json.loads((folder/'record_qualification.json').read_text())
        if old['qualified']:raise RuntimeError('Original failed LOG evidence required')
        history.mkdir(parents=True,exist_ok=False);saved=[]
        for source in(folder/'record_qualification.json',folder/'minimum_raw_manifest.json',folder/'result.json',OUT/'VisCDF_online'/tag/'D4.json'):
            target=history/source.name;shutil.copyfile(source,target)
            if sha(source)!=sha(target):raise RuntimeError('Evidence copy differs')
            saved.append(dict(source=str(source),copy=str(target),sha256=sha(target)))
        immutable(marker,dict(kind='derived_filter_binding_failure',original_errors=old['errors'],
            originals=saved,full_minimum_raw_required_until_inline_report=True,no_experiment_retry=True))
    evidence=json.loads(marker.read_text())
    for row in evidence['originals']:
        if sha(row['copy'])!=row['sha256']:raise RuntimeError('Failed review history changed')
    original_result=sha(folder/'result.json')
    from finalize_window import finish_qualification
    finish_qualification(tag,verify_retained_inputs=True)
    if sha(folder/'result.json')!=original_result:raise RuntimeError('Scientific outcome changed')
    from paper_bundle import prepare,replay
    packet=prepare(26,tag);proof=replay(26,tag)
    receipt=dict(full_raw_retained=True,raw_retirement_performed=False,tag=tag,
        marker_sha256=sha(marker),minimum_raw_manifest_sha256=sha(folder/'minimum_raw_manifest.json'),
        result_sha256=original_result,qualification_sha256=sha(folder/'record_qualification.json'),
        package=str(packet),package_sha256=sha(packet),replay_sha256=sha(packet.with_suffix('.replay.json')),
        check_sha256=sha(OUT/'checks/native_filter_lineage.json'),
        repair_commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=str(WORKTREE),text=True).strip())
    save(folder/'protected_raw_retention.json',receipt)
    print('Original raw retained; derived review and paper replay passed',tag,flush=True)

def verify(folder):
    receipt=json.loads((folder/'protected_raw_retention.json').read_text())
    if not receipt['full_raw_retained']or receipt['raw_retirement_performed']:raise RuntimeError('Not a full raw retention exception')
    for name,key in(('recording_anomaly.json','marker_sha256'),('minimum_raw_manifest.json','minimum_raw_manifest_sha256'),('result.json','result_sha256'),('record_qualification.json','qualification_sha256')):
        if sha(folder/name)!=receipt[key]:raise RuntimeError('Protected retained review differs '+name)
    packet=Path(receipt['package'])
    if sha(packet)!=receipt['package_sha256']or sha(packet.with_suffix('.replay.json'))!=receipt['replay_sha256']:raise RuntimeError('Protected paper replay changed')
    for row in json.loads((folder/'minimum_raw_manifest.json').read_text())['files']:
        if not Path(row['file']).is_file():raise RuntimeError('Protected raw input missing')

if __name__=='__main__':
    from host_control import paused_GEN
    with paused_GEN('Retained LOG anomaly repair; no task or model execution'):
        with allocation('Raw-preserving derived qualification repair'):run(sys.argv[1])
