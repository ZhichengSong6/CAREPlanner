"""Round31 launch conditions; model V1 and all safety limits stay bound."""
from common31 import *
def conditions(*,rehearsal,p0,smokes,static,paper,auxiliary,contact,line_stop,pending,formal,nonformal,disk_good,bytes_used,test=False):
    reasons=[]
    for ok,msg in[(not test,'test windows forbidden'),(not contact,'contact stop'),(not line_stop,'deployment line stopped'),(not pending,'unclassified prior launch'),(formal<185 and nonformal<30,'quota exhausted'),(smokes,'16 smoke qualification missing'),(static,'static precheck missing'),(paper,'historical58 SHA check missing'),(auxiliary,'auxiliary offline regressions/freeze missing'),(disk_good,'disk monitor not current'),(bytes_used is not None and bytes_used+14e9<=100e9,'14GB reserve unavailable'),(p0 or rehearsal=='R-CLEAN','P0 qualification missing')]:
        if not ok:reasons.append(msg)
    return reasons
def scientific_smokes(row,record,out):
    """Same original16 receipts, namespaced by the enrolled scientific build."""
    variant=row.get('incremental_variant','F1')
    if variant not in ('F1','F2_1','F2_1r1','F2_3','F2_4','F2_5'):return False
    path=out/variant/'deployment_qualified.json'
    if not path.exists():return False
    proof=json.loads(path.read_text())
    if not proof.get('qualified') or proof.get('native_manifest_sha256')!=record['native_manifest_sha256']:return False
    rows=proof.get('rows',[])
    if {r['index']for r in rows}!=set(range(16)) or not all(r['qualified']for r in rows):return False
    for item in rows:
        actual=out/variant/'SMOKE'/(str(item['index'])+'.json')
        if not actual.exists():return False
        detail=json.loads(actual.read_text())
        if not detail.get('qualified') or detail.get('native_manifest_sha256')!=record['native_manifest_sha256']:return False
    return True

def check(record):
    from launch_evidence import counts
    from disk_accounting import reasons as disk_reasons
    from register_windows import register
    from deployment_identity import fingerprint
    from audit31 import frozen
    row=json.loads(Path(record['environment']['CARE_ROUND25_REGISTRATION_FILE']).read_text())['rows'][record['index']];c=counts();disk=json.loads((STUDY/'viscdf_round23/disk_v2/live.json').read_text())
    def good(p):return p.exists()and json.loads(p.read_text()).get('qualified')is True
    smoke=True
    if row.get('f1_features'):
        smoke=scientific_smokes(row,record,OUT)
    else:
        for profile in register('SMOKE'):
            p=OUT/'SMOKE/qualified'/('%s_%02d.json'%(profile['report_stack'],profile['generated_scene_index']))
            if not good(p):smoke=False;continue
            if json.loads(p.read_text())['deployment_identity']!=fingerprint(profile):smoke=False
    auxiliary=good(OUT/'AUX/qualified.json')
    if auxiliary:
        for r in json.loads((OUT/'AUX/frozen_gates.json').read_text())['files']:
            if sha(r['file'])!=r['sha256']:auxiliary=False
    errors=conditions(rehearsal=row.get('rehearsal'),p0=good(OUT/'P0/qualified.json'),smokes=smoke,static=good(OUT/'PREFLT/latest_static.json'),paper=good(OUT/'AUX/paper36.json'),auxiliary=auxiliary,contact=(OUT/'contact_stop.json').exists(),line_stop=(OUT/'P0/line_stop.json').exists(),pending=c['pending'],formal=c['formal'],nonformal=c['non_motion'],disk_good=not disk_reasons(disk)and disk.get('watch_tag')==record['tag'],bytes_used=disk.get('project_upper_bytes'),test=row.get('report_group')=='TEST')
    if(OUT/'online_stop.json').exists():errors.append('Current safety event needs retained closure before next task')
    if list((OUT/'windows').glob('*/diagnostic_abort.json')):errors.append('Unresolved auxiliary window abort')
    review=json.loads((OUT/'DA/runtime_review.json').read_text())
    if not review['qualified']or review['unclassified']:errors.append('Auxiliary audit incomplete')
    base=Path(__file__).parent
    for r in review['rows']:
        if sha(base/r['file'])!=r['sha256']:errors.append('Auxiliary source changed after audit '+r['file'])
    manifest=OUT/'c'/row['native_record']
    if sha(manifest)!=record['native_manifest_sha256']:errors.append('Prepared native manifest changed')
    frozen()
    m=json.loads(manifest.read_text())
    for rel,h in m['changed_sources'].items():assert sha(Path(m['source_tree'])/rel)==h
    for b in m['binaries'].values():assert sha(b['file'])==b['sha256']
    result=dict(allowed=not errors,errors=errors,disk=disk,wall_ns=time.time_ns(),tag=record['tag'],cohort=row['report_group'],counts=c,rehearsal=row.get('rehearsal'),index=record['index'])
    save(OUT/'windows'/record['tag']/'prelaunch_gate.json',result)
    if errors:raise RuntimeError('Round31 launch gate: '+str(errors))
    return result
