"""Round25 launch qualification. Reading a gate never clears any stop file."""
import json,time
from pathlib import Path
from runtime_common import OUT,DISK,WORKTREE,R25,CONTROLLER,sha
from disk_accounting import reasons

def check(kind,first=False,rehearsal=False):
    row=json.loads((DISK/'live.json').read_text());errors=reasons(row);used=row.get('project_upper_bytes')
    if(OUT/'P0/line_stop.json').exists():errors.append('Round28 deployment line stopped after repeated freshness failures')
    if(OUT/'contact_stop.json').exists():errors.append('Contact: every further launch forbidden')
    contract=OUT/'PREREG/status.json'
    if kind!='GEN_load_only'and(not contract.exists()or not json.loads(contract.read_text()).get('qualified')):
        errors.append('Round28 test protocol must be fully frozen before any new task including rehearsals')
    if kind!='GEN_load_only':
        from register_windows import register
        from deployment_identity import fingerprint
        for profile in register('SMOKE'):
            proof=OUT/'SMOKE/qualified'/('%s_%02d.json'%(profile['report_stack'],profile['generated_scene_index']))
            if not proof.exists():errors.append('Missing deployment smoke '+proof.stem);continue
            receipt=json.loads(proof.read_text())
            if not receipt.get('qualified')or receipt.get('benchmark_arm_count')!=0 or receipt.get('planner_motion_commands')!=0:
                errors.append('Unqualified deployment smoke '+proof.stem)
            elif receipt.get('deployment_identity')!=fingerprint(profile):errors.append('Stale deployment smoke '+proof.stem)
    baseline=OUT/'controller/baseline.json'
    if not baseline.exists():errors.append('stock controller baseline missing before launch')
    elif sha(baseline)!=sha(R25/'controller/baseline.json')or json.loads(baseline.read_text()).get('fingerprint')!=CONTROLLER:
        errors.append('inherited stock controller baseline identity differs')
    output_gate=OUT/'build/stock_output_gate.json'
    if not output_gate.exists():errors.append('passive stock output audit receipt missing before launch')
    elif sha(output_gate)!=sha(R25/'build/stock_output_gate.json'):
        errors.append('passive stock output audit receipt differs')
    else:
        binding=json.loads(output_gate.read_text())
        if not binding.get('passive_only')or not Path(binding['file']).exists()or sha(binding['file'])!=binding['sha256']:
            errors.append('passive stock output audit library differs')
    dependency_check=OUT/'checks/prearm_fixed_dependencies.json'
    dependency=json.loads(dependency_check.read_text())if dependency_check.exists()else{}
    if dependency.get('passed')is not True or dependency.get('start_gate_source_sha256')!=sha(__file__):
        errors.append('prearm dependency fixture missing or stale')
    if used is None:errors.append('no completed project scan')
    else:
        if used+4_000_000_000+10_000_000_000>100_000_000_000:errors.append('insufficient14GB start reserve')
        # Revision C:14GB reserve only;60GB is a target, not an additional start gate.
        if used>92_000_000_000:errors.append('above92GB pause threshold')
    if (OUT/'online_stop.json').exists():errors.append('round25 global stop retained')
    if list((OUT/'windows').glob('*/diagnostic_abort.json')):
        errors.append('Unarchived diagnostic marker: independent review and committed repair required before another launch')
    from stop_archive import diagnostic_path
    for receipt in (OUT/'ST/marker_moves').glob('*.json'):
        try:diagnostic_path(OUT/'windows'/receipt.stem)
        except (OSError,ValueError,RuntimeError,KeyError):errors.append('Archived diagnostic evidence is incomplete or changed: '+receipt.stem)
    scope=OUT/'pending_D4_filter_scope.json'
    if kind!='GEN_load_only'and scope.exists():
        decision=json.loads(scope.read_text())
        if decision.get('pending')or decision.get('online_paused_by_user'):errors.append('D4 filter-scope decision or user online pause is pending')
    if kind not in('F0L','AV-R','AV-G','AV-RG','EtP','GEN_load_only'):
        errors.append('Round26 permits frozen F0L/AV and EtP rehearsal only; brake stacks forbidden')
        return dict(allowed=False,kind=kind,reasons=errors,disk=row)
    required={'F0L':['CB','DA','DA_RUNTIME'],'AV-R':['CB','DA','DA_RUNTIME','AVX_SEMANTICS'],
        'AV-G':['CB','DA','DA_RUNTIME','AVX_SEMANTICS'],'AV-RG':['CB','DA','DA_RUNTIME','AVX_SEMANTICS'],
        'EtP':['CB','DA','DA_RUNTIME','DA_ETP'],
        'GEN_load_only':['GEN_C']}[kind]
    if not rehearsal and kind!='GEN_load_only':required=required+['RH_'+kind]
    for key in required:
        path=OUT/'qualification'/(key+'.json')
        if not path.exists() or json.loads(path.read_text()).get('qualified') is not True:errors.append(key+' not qualified')
        elif key=='DA_RUNTIME':
            receipt=json.loads(path.read_text());review=OUT/'DA/runtime_review.json'
            value=json.loads(review.read_text())if review.exists()else{}
            if not value.get('qualified')or sha(review)!=receipt.get('review_sha256'):
                errors.append('runtime audit receipt is stale or failed')
            elif any(sha(WORKTREE/r['file'])!=r['sha256']for r in value['rows']+value['additional_helpers']):
                errors.append('runtime helper changed after its audit')
        elif key=='DA_ETP':
            q=json.loads(path.read_text());audit=Path(q['audit']);active=OUT/'ETP/active_build.json'
            if not audit.exists()or sha(audit)!=q.get('audit_sha256')or not active.exists():
                errors.append('EtP audit/active build binding missing or stale')
            else:
                selected=json.loads(active.read_text());manifest=Path(selected['manifest'])
                if sha(manifest)!=q.get('manifest_sha256')or sha(manifest)!=selected.get('manifest_sha256'):
                    errors.append('EtP manifest differs from its source audit')
                else:
                    m=json.loads(manifest.read_text());tree=Path(m['source_tree'])
                    if any(sha(tree/rel)!=h for rel,h in m['changed_sources'].items()):errors.append('EtP enrolled source changed')
                    geometry=m['EtP_geometry_library']
                    if sha(geometry['file'])!=geometry['sha256']:errors.append('EtP geometry library changed')
    return dict(allowed=not errors,kind=kind,reasons=errors,disk=row)
