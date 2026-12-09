"""Round29 prelaunch gates; no tracing requirement or old-round marker mutation."""
from round26_common import *

def check(record):
    from launch_evidence import counts
    from disk_accounting import reasons
    from register_windows import register
    from deployment_identity import fingerprint
    row=json.loads(Path(record['environment']['CARE_ROUND25_REGISTRATION_FILE']).read_text())['rows'][record['index']]
    c=counts();errors=[]
    if c['pending']:errors.append('unresolved launch')
    if c['formal']>=70 or c['non_motion']>=25:errors.append('Round30 quota exhausted')
    if row['report_group']=='TEST':errors.append('Round30 test windows forbidden unconditionally')
    if row['report_stack']=='F0L'and not row.get('rehearsal'):errors.append('Round29 F0L baseline must not be rerun')
    validation=OUT/'DK/prelaunch_validation.json'
    if not validation.exists()or not json.loads(validation.read_text()).get('qualified'):errors.append('P0 post-cleanup static/smoke/paper verification incomplete')
    if(OUT/'contact_stop.json').exists():errors.append('contact forbids every launch')
    if(OUT/'P0/line_stop.json').exists():errors.append('P0 line stopped')
    if(OUT/'online_stop.json').exists():errors.append('current safety event must be closed and retained before another launch')
    if list((OUT/'windows').glob('*/diagnostic_abort.json')):errors.append('unresolved diagnostic stop')
    disk=json.loads((DISK/'live.json').read_text());errors+=reasons(disk)
    if disk.get('watch_tag')!=record['tag']:errors.append('disk coverage tag mismatch')
    used=disk.get('project_upper_bytes')
    if used is None or used+14e9>100e9 or used>92e9:errors.append('disk14GB reserve unavailable')
    for profile in register('SMOKE'):
        p=OUT/'SMOKE/qualified'/('%s_%02d.json'%(profile['report_stack'],profile['generated_scene_index']))
        if not p.exists():errors.append('missing smoke '+p.stem);continue
        r=json.loads(p.read_text())
        if not r.get('qualified')or r['deployment_identity']!=fingerprint(profile):errors.append('failed/stale smoke '+p.stem)
    for name,wanted in [('test_order.json','14891501332182c1d1d2f5fa1a69a25417da64d3cd0c6369cc7c3188d470cbaf'),('analysis_contract.json','e5c57129108b25af247f85d66d4ae2982bcbfb1bc8edfdc22c352911bf9083a4')]:
        if sha(OUT/'PREREG'/name)!=wanted:errors.append('frozen preregistration changed')
    if not(OUT/'PREREG/decision_export_addendum.json').exists():errors.append('decision export addendum absent')
    audit=json.loads((OUT/'DA/runtime_review.json').read_text())
    if not audit['qualified']or audit['unclassified']:errors.append('unclassified helper differences')
    for r in audit['rows']:
        if sha(WORKTREE/'experiments/viscdf_round30'/r['file'])!=r['sha256']:errors.append('helper changed after audit '+r['file'])
    p=OUT/'c'/row['native_record']
    if sha(p)!=record['native_manifest_sha256']:errors.append('prepared native manifest changed')
    m=json.loads(p.read_text())
    for rel,h in m['changed_sources'].items():
        if sha(Path(m['source_tree'])/rel)!=h:errors.append('frozen source changed '+rel)
    for r in m['binaries'].values():
        if sha(r['file'])!=r['sha256']:errors.append('frozen binary changed')
    if json.loads((OUT/'controller/baseline.json').read_text())['fingerprint']!=CONTROLLER:errors.append('controller baseline mismatch')
    gate=json.loads((OUT/'build/stock_output_gate.json').read_text())
    if sha(gate['file'])!=gate['sha256']:errors.append('stock passive audit changed')
    if row['report_group']=='TEST':
        p=OUT/'GATE/test.json'
        if not p.exists()or not json.loads(p.read_text()).get('qualified'):errors.append('test gate8 not passed')
    if not row.get('rehearsal'):
        key='RH_GEN'if row['report_group']=='GEN-DEV'else'RH_'+row['report_stack'];p=OUT/'qualification'/(key+'.json')
        if not p.exists()or not json.loads(p.read_text()).get('qualified'):errors.append('corresponding rehearsal absent '+key)
    result=dict(allowed=not errors,errors=errors,disk=disk,wall_ns=time.time_ns(),tag=record['tag'],cohort=row['report_group'],counts=c)
    save(OUT/'windows'/record['tag']/'prelaunch_gate.json',result)
    if errors:raise RuntimeError('Round29 launch gate: '+str(errors))
    return result
