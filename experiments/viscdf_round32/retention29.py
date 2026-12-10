"""Round29 new-window-only verified compression; never retire historical data."""
import argparse,zipfile
from round26_common import *

def keep_failed_rehearsal(tag):
    folder=OUT/'windows'/tag;prepared=json.loads((folder/'prepared.json').read_text());row=json.loads(Path(prepared['environment']['CARE_ROUND25_REGISTRATION_FILE']).read_text())['rows'][prepared['index']]
    qualification=OUT/'qualification'/('RH_'+row['report_stack']+'.json')
    if not row.get('rehearsal')or not qualification.exists()or json.loads(qualification.read_text())['qualified']:raise RuntimeError('Requires explicitly failed rehearsal')
    result=json.loads((folder/'result.json').read_text())
    if not result['valid']or not result['safety_pass']or not json.loads((folder/'record_qualification.json').read_text())['qualified']:raise RuntimeError('Invalid/unsafe/unlogged rehearsal keeps original raw without normal packet processing')
    from wall29 import run as wall
    wall(tag)
    from paper_bundle import prepare,replay
    packet=prepare(32,tag);proof=replay(32,tag)
    if not proof['passed']:raise RuntimeError('Failed rehearsal retained-core replay differs')
    manifest=folder/'minimum_raw_manifest.json';raw=json.loads(manifest.read_text())
    for item in raw['files']:
        if sha(item['file'])!=item['sha256']:raise RuntimeError('Original failed rehearsal minimum input differs')
    audit=OUT/'decision_audit'/tag
    value=dict(tag=tag,status='completed',core=str(packet),core_bytes=packet.stat().st_size,core_sha256=sha(packet),audit_bytes=sum(p.stat().st_size for p in audit.iterdir()if p.is_file()),failed_rehearsal=True,raw_retirement_performed=False,complete_original_minimum_raw_kept=True,minimum_raw_manifest=str(manifest),minimum_raw_manifest_sha256=sha(manifest),raw_logical_bytes=sum(r['bytes']for r in raw['files']),scope='Conservative retained superset: complete original minimum raw, including every1ms pre/post sample and every available event interval. No failure is requalified or retried.',wall_ns=time.time_ns())
    if value['core_bytes']>50000000 or value['audit_bytes']>50000000:raise RuntimeError('Core/audit cap failed; original raw remains')
    save(OUT/'minimum_raw29'/tag/'full_preservation.json',value);save(OUT/'compression29'/(tag+'.json'),value)
    from static29 import run as static
    from audit_runtime import run as source_audit
    static();source_audit();print('FAILED_REHEARSAL_FULL_RAW_PRESERVED',tag,value['raw_logical_bytes']/1e9,flush=True)

def resume_postcheck(tag):
    intent=OUT/'compression29'/(tag+'.json');r=json.loads(intent.read_text())
    retired=json.loads((OUT/'paper_retirement/round32'/(tag+'.json')).read_text())
    proof=json.loads(Path(r['core']).with_suffix('.replay.json').read_text())
    if not retired['completed']or not proof['passed']or sha(r['core'])!=r['core_sha256']or retired['package_sha256']!=r['core_sha256']:raise RuntimeError('Cannot resume without completed exact verified retirement')
    from static29 import run as static
    from audit_runtime import run as audit
    static();audit()
    r.update(status='completed',ended_wall_ns=time.time_ns(),static_precheck_sha256=sha(OUT/'PREFLT/latest_static.json'),postcheck_resumed_only=True)
    save(intent,r);save(OUT/'checks'/('compression_postcheck_resume_'+tag+'.json'),dict(tag=tag,raw_retirement_not_repeated=True,verified_core_SHA_unchanged=True,static_and_source_audit_passed=True,reason='New not-yet-executed historical compression helper had a syntax error caught by auxiliary AST audit after this completed retirement; corrected before any next launch.'))
    print('COMPRESSION_POSTCHECK_RESUMED',tag,flush=True)

def normal(tag):
    if not tag.startswith('c642'):raise RuntimeError('Only new Round31 raw may enter rolling retention')
    folder=OUT/'windows'/tag;prepared=json.loads((folder/'prepared.json').read_text())
    if Path(prepared['folder'])!=ROOT/'.runtime_tmp'/tag:raise RuntimeError('Unexpected private data scope')
    result=json.loads((folder/'result.json').read_text())
    if not result['valid']or not result['safety_pass']:raise RuntimeError('Use separately verified minimum evidence for unsafe/invalid windows')
    from wall29 import run as wall
    wall(tag)
    from decision_export29 import run
    if not(folder/'decision_export.json').exists():run(tag)
    from paper_bundle import prepare,replay,retire
    packet=prepare(32,tag);proof=replay(32,tag)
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
    diagnostic_proof=audit.parent/'full_maps_preservation.json'
    limit=200000000 if diagnostic_proof.exists()and json.loads(diagnostic_proof.read_text()).get('qualified')and json.loads(diagnostic_proof.read_text()).get('diagnostic_scope')else 50000000
    assert total_audit<=limit,'Combined audit attachments exceed their registered diagnostic/normal cap'
    intent=OUT/'compression29'/(tag+'.json')
    save(intent,dict(tag=tag,wall_ns=time.time_ns(),existing_historical_files_touched=False,core=str(packet),core_bytes=packet.stat().st_size,core_sha256=sha(packet),audit=str(audit),audit_bytes=total_audit,audit_sha256=sha(audit),trace_bundle=None if trace_bundle is None else str(trace_bundle),trace_bundle_sha256=None if trace_bundle is None else sha(trace_bundle),paper_replay_sha256=sha(packet.with_suffix('.replay.json')),status='verified_before_retirement'))
    from minimum29 import postprint
    postprint(tag,packet)
    retire(32,tag)
    # Every retirement is followed by a read-only static precheck before launch.
    from static29 import run as static
    static()
    # Refresh the classified auxiliary hashes between windows, never while
    # the simulation runs, before a serial coordinator can prepare its next row.
    from audit_runtime import run as audit
    audit()
    r=json.loads(intent.read_text());r.update(status='completed',ended_wall_ns=time.time_ns(),static_precheck_sha256=sha(OUT/'PREFLT/latest_static.json'));save(intent,r)
    print('ROUND29_COMPRESSION_PASS',tag,'core_MB',packet.stat().st_size/1e6,'audit_MB',total_audit/1e6,flush=True)
if __name__=='__main__'and '--infrastructure-check'in __import__('sys').argv:
    from infrastructure_check31 import entry
    entry('retention29',__import__('sys').argv[1:]);raise SystemExit(0)
if __name__=='__main__':
    args=__import__('sys').argv
    keep_failed_rehearsal(args[1])if len(args)>2 and args[2]=='--keep-failed-rehearsal'else resume_postcheck(args[1])if len(args)>2 and args[2]=='--resume-postcheck'else normal(args[1])
