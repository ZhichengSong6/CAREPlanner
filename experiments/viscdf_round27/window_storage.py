"""Preserve every numerical payload; remove only verified duplicate containers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile
from runtime_common import ROOT,OUT,DISK,sha,save


def maintain(tag):
    folder=OUT/'windows'/tag;prepared=json.loads((folder/'prepared.json').read_text());rt=Path(prepared['folder'])/'baseline/fixed/runtime'
    receipt=Path(prepared['folder'])/'baseline/runs'/(tag+'.json')
    if json.loads(receipt.read_text()).get('status')!='COMPLETE' or not (folder/'result.json').exists():
        raise RuntimeError('Storage conversion requires a completed, measured window')
    import round20_lossless_snapshots as lossless
    # Only output-path adaptation. Its encoder verifies every original full
    # floating payload SHA after decoding before deleting an old container.
    class Here:
        def __truediv__(self,key):
            if key!='snapshots':raise RuntimeError('Unexpected lossless output route')
            return OUT/'windows'
    lossless.stage=lambda root:Here()
    # Raw full-float frames are already the complete retained evidence.
    # Re-encode only when reserve benefits from it, rather than spending
    # several minutes recompressing every safely budgeted window.
    usage=json.loads((DISK/'live.json').read_text())['project_upper_bytes']
    # Normal Round26 streams are retired only after the verified paper replay.
    # Re-encoding every full floating frame immediately before that retirement
    # wastes host time. Keep the original full frames until qualification and
    # paper replay; known anomalies may still benefit from lossless encoding.
    from stop_archive import diagnostic_path
    anomaly=diagnostic_path(folder).exists()or(OUT/'online_stop.json').exists()
    if usage>84_000_000_000 and anomaly:lossless.run(ROOT,tag)
    save(folder/'raw_encoding_policy.json',dict(full_numerical_payloads_retained=True,
        lossless_reencoding_requested=usage>84_000_000_000 and anomaly,
        paper_retirement_still_requires_qualified_record_and_exact_replay=True,
        reason='Skip full-map re-encoding before normal verified paper retirement; never delete unverified inputs.'))
    archive=next(rt.glob('*live_'+tag+'.zip'));retained=folder/'native_original.zip'
    if not retained.exists():os.link(archive,retained)
    if sha(retained)!=sha(archive):raise RuntimeError('Raw archive hardlink mismatch')
    removed=[]
    bag=Path(json.loads((folder/'result.json').read_text())['raw_run_directory'])/'geometry_observations.bag'
    if bag.exists():
        with ZipFile(retained) as z:
            name='run/geometry_observations.bag'
            if z.getinfo(name).file_size!=bag.stat().st_size:raise RuntimeError('Archived duplicate bag length differs')
            h=hashlib.sha256()
            with z.open(name) as stream:
                for b in iter(lambda:stream.read(1<<20),b''):h.update(b)
        if h.hexdigest()!=sha(bag):raise RuntimeError('Archived duplicate bag bytes differ')
        removed.append(dict(file=str(bag),bytes=bag.stat().st_size,sha256=h.hexdigest(),retained_archive=str(retained),member=name))
        bag.unlink()
    save(folder/'duplicate_raw_deleted.json',dict(removed=removed,unique_raw_payloads_deleted=False))
    paths=[retained,folder/'physics.bin',*folder.glob('float_map.*'),folder/'initial_native_state.npy',folder/'bootstrap.json',
           folder/'live_attestation.json',folder/'stop.latch',*folder.glob('stop.latch.events.bin'),folder/'supervisor_heartbeat.jsonl',folder/'supervisor_live.json',folder/'arm_events.jsonl',folder/'readiness_membership.jsonl',*folder.glob('command_audit/*'),*folder.glob('viscdf_audit/*'),*folder.glob('map_use_audit/*'),*folder.glob('model_payload_audit/*'),*folder.glob('sensor_write_audit/*')]
    rows=[dict(file=str(p),sha256=sha(p),bytes=p.stat().st_size) for p in dict.fromkeys(paths) if p.exists()]
    save(folder/'minimum_raw_manifest.json',dict(tag=tag,files=rows,logical_bytes=sum(r['bytes'] for r in rows),
         all_numerical_map_frames_retained=True,raw_bag_and_CSVs_retained_in_zip=True,
         retirement_policy='Round25: verified retained-set replay permits normal safe or checked facility-free unreached retirement. Safety/facility anomalies retain full minimum raw set until report.'))
    print(tag,'minimum raw GB',sum(r['bytes'] for r in rows)/1e9,flush=True)


if __name__=='__main__':
    sys.path.extend([str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])
    p=argparse.ArgumentParser();p.add_argument('tags',nargs='+');a=p.parse_args()
    for tag in a.tags:maintain(tag)
