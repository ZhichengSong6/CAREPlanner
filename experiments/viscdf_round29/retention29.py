"""Round29 new-window-only verified compression; never retire historical data."""
import argparse,zipfile
from round26_common import *

def normal(tag):
    if not tag.startswith('c639'):raise RuntimeError('Historical files forbidden in Round29 normal-window compression')
    folder=OUT/'windows'/tag;prepared=json.loads((folder/'prepared.json').read_text())
    if Path(prepared['folder'])!=ROOT/'.runtime_tmp'/tag:raise RuntimeError('Unexpected private data scope')
    result=json.loads((folder/'result.json').read_text())
    if not result['valid']or not result['safety_pass']:raise RuntimeError('Use separately verified minimum evidence for unsafe/invalid windows')
    from wall29 import run as wall
    wall(tag)
    from decision_export29 import run
    if not(folder/'decision_export.json').exists():run(tag)
    from paper_bundle import prepare,replay,retire
    packet=prepare(29,tag);proof=replay(29,tag)
    assert proof['passed'] and packet.stat().st_size<=50000000
    audit=OUT/'decision_audit'/tag/'published_decision_payloads.json.gz'
    traces=[p for p in(folder/'file_opens').glob('*')if p.is_file()and not p.is_symlink()]
    trace_bundle=None
    if traces:
        trace_bundle=audit.parent/'planning_file_traces.zip'
        with zipfile.ZipFile(trace_bundle,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6)as z:
            for p in traces:z.write(p,p.name)
        with zipfile.ZipFile(trace_bundle)as z:
            for p in traces:
                if __import__('hashlib').sha256(z.read(p.name)).hexdigest()!=sha(p):raise RuntimeError('Planning file trace archive differs')
    total_audit=sum(p.stat().st_size for p in audit.parent.iterdir()if p.is_file())
    assert total_audit<=50000000,'Combined audit attachments exceed50MB'
    intent=OUT/'compression29'/(tag+'.json')
    save(intent,dict(tag=tag,wall_ns=time.time_ns(),existing_historical_files_touched=False,core=str(packet),core_bytes=packet.stat().st_size,core_sha256=sha(packet),audit=str(audit),audit_bytes=total_audit,audit_sha256=sha(audit),trace_bundle=None if trace_bundle is None else str(trace_bundle),trace_bundle_sha256=None if trace_bundle is None else sha(trace_bundle),paper_replay_sha256=sha(packet.with_suffix('.replay.json')),status='verified_before_retirement'))
    from minimum29 import postprint
    postprint(tag,packet)
    retire(29,tag)
    # Every retirement is followed by a read-only static precheck before launch.
    from static29 import run as static
    static()
    # Refresh the classified auxiliary hashes between windows, never while
    # the simulation runs, before a serial coordinator can prepare its next row.
    from audit_runtime import run as audit
    audit()
    r=json.loads(intent.read_text());r.update(status='completed',ended_wall_ns=time.time_ns(),static_precheck_sha256=sha(OUT/'PREFLT/latest_static.json'));save(intent,r)
    print('ROUND29_COMPRESSION_PASS',tag,'core_MB',packet.stat().st_size/1e6,'audit_MB',total_audit/1e6,flush=True)
if __name__=='__main__':normal(__import__('sys').argv[1])
