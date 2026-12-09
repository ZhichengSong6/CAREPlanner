"""Existing all-frame encoder, preserving scientific outcomes and full maps.

Original compressed containers are replaced only after every decoded frame
SHA matches. Their original indices/manifests and all ZIP bytes remain.
"""
import shutil,sys
from round26_common import *

def run(tag):
    folder=OUT/'windows'/tag
    if not(folder/'recording_anomaly.json').exists():raise RuntimeError('Explicit protected recording anomaly required')
    from retain_record_anomaly import verify
    verify(folder)
    old={name:sha(folder/name)for name in('result.json','native_original.zip','physical_distances.npz','producer_proof.json')}
    history=OUT/'raw_encoding_history'/tag;history.mkdir(parents=True,exist_ok=True)
    for name in('minimum_raw_manifest.json','protected_raw_retention.json','record_qualification.json'):
        source=folder/name;target=history/name
        if target.exists():
            if sha(target)!=sha(source):raise RuntimeError('Never overwrite pre-encoding evidence')
        else:shutil.copyfile(source,target)
    manifest=json.loads((folder/'minimum_raw_manifest.json').read_text())
    for row in manifest['files']:
        if sha(row['file'])!=row['sha256']:raise RuntimeError('Original raw input differs')
    from window_storage import maintain
    import round20_lossless_snapshots as lossless
    class Here:
        def __truediv__(self,key):
            if key!='snapshots':raise RuntimeError('Wrong encoder authority')
            return OUT/'windows'
    lossless.stage=lambda root:Here()
    lossless.run(ROOT,tag)
    report=json.loads((folder/'float_map.delta.json').read_text())
    if not report['all_frames_retained']or report['unread_frames_removed']!=0 or not all(r['every_full_payload_sha256_equal']for r in report['files']):raise RuntimeError('Full frame equivalence required')
    maintain(tag)
    for name,h in old.items():
        if sha(folder/name)!=h:raise RuntimeError('Scientific/native evidence changed '+name)
    from retain_record_anomaly import run as requalify
    requalify(tag)
    for name,h in old.items():
        if sha(folder/name)!=h:raise RuntimeError('Scientific/native evidence changed')
    verify(folder)
    save(history/'encoding_review.json',dict(passed=True,originals=old,
        encoder_source_sha256=sha(lossless.__file__),full_frame_receipt_sha256=sha(folder/'float_map.delta.json'),
        replaced_containers=report['files'],bytes_released=report['bytes_released'],
        original_indices_retained=True,original_raw_manifest=str(history/'minimum_raw_manifest.json'),
        no_frames_deleted=True,all_floating_bytes_identical=True,native_ZIP_unchanged=True,
        compressed_container_bytes_not_claimed_identical=True,no_task_retry=True))
    print('Protected map encoding PASS; all frames retained; released_GB',report['bytes_released']/1e9,flush=True)

if __name__=='__main__':
    sys.path.extend([str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])
    from host_control import paused_GEN
    with paused_GEN('Full protected map payload encoding, no experiment or frame removal'):
        with allocation('Verified all-frame snapshot encoding'):run(sys.argv[1])
