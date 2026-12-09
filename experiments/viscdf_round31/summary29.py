"""Deterministic retained-core development summary; never starts experiments."""
import zipfile
from collections import Counter
from round26_common import *

def development(cohort='GEN'):
    registration=OUT/'windows'/('preregistration_'+cohort+'.json');plans=json.loads(registration.read_text())['rows'][:10];scenes={s['index']:s for s in json.loads((OUT/'GEN/final_manifest.json').read_text())['scenes']};rows=[]
    for i,plan in enumerate(plans):
        matches=[]
        for p in(OUT/'windows').glob('*/prepared.json'):
            r=json.loads(p.read_text())
            if r['index']==i and r['environment']['CARE_ROUND25_REGISTRATION_FILE']==str(registration):matches.append((p.parent,r))
        if len(matches)!=1:raise RuntimeError('Requires exactly one actual outcome for each fixed development scene')
        folder,prepared=matches[0];result=json.loads((folder/'result.json').read_text());qual=json.loads((folder/'record_qualification.json').read_text());compression=json.loads((OUT/'compression29'/(folder.name+'.json')).read_text());packet=Path(compression['core'])
        if not result['valid']or not qual['qualified']or compression['status']!='completed'or sha(packet)!=compression['core_sha256']:raise RuntimeError('Incomplete development qualification/compression')
        with zipfile.ZipFile(packet)as z:
            wall=json.loads(z.read('window/WALL.json'));controller=json.loads(z.read('window/controller_fingerprint.json'));proof=json.loads(z.read('window/producer_proof.json'))
        assert controller['qualified']and controller['actual_fingerprint']==CONTROLLER
        cause=None
        if not result['reached']:
            cause=json.loads((OUT/'failure_causes'/(folder.name+'.json')).read_text());assert cause['checked']
        rows.append(dict(scene=plan['generated_scene_index'],case=plan['case'],category=plan['generated_category'],tag=folder.name,mode=plan['report_stack'],new_start_goal=plan['generated_scene_index']in[6,16,17,19,25,26,39],reached=result['reached'],arrival_sim_s=result['arrival_sim_s'],final_distance_cm=result['final_distance_cm'],d_min_mm=result['d_min_m']*1000,penetration_upper_mm=result['penetration_upper_mm'],contacts=result['moving_contact_frames'],continuations=result['original_continuations'],RTF_min=result['RTF_min'],RTF_median=result['RTF_median'],startup_to_cleanup_wall_s=wall['startup_to_cleanup_wall_s'],arm_to_arrival_wall_s=wall['arm_to_arrival_wall_s'],cause=None if cause is None else cause['primary_name'],last_progress_1mm_s=None if cause is None else cause['evidence']['last_progress_1mm_s'],last_hold_event=None if cause is None else cause['evidence']['last_hold_event'],core_bytes=compression['core_bytes'],audit_bytes=compression['audit_bytes'],native_manifest_sha256=prepared['native_manifest_sha256'],LOG_qualified=True,S6_passed=result['S6_passed'],core_sha256=sha(packet)))
    categories=[]
    for key in('no_workspace_obstacle','nonblocking','detour','narrow_channel'):
        subset=[r for r in rows if r['category']==key];categories.append(dict(category=key,total=len(subset),reached=sum(r['reached']for r in subset)))
    reached=sum(r['reached']for r in rows);hard=[r for r in rows if r['category']in('detour','narrow_channel')];hard_reached=sum(r['reached']for r in hard)
    passed=reached>=8 and hard_reached>=3;pending=reached in(6,7)or hard_reached==2;failed=reached<=5 or hard_reached<=1
    label='通过'if passed else'不通过（命中困难类失败条件）'if failed else'待定'
    output=dict(cohort=cohort,valid_windows=len(rows),rows=rows,categories=categories,reached=reached,hard_total=len(hard),hard_reached=hard_reached,performance_label=label,automatic_test_gate_pass=passed,registered_conditions=dict(pass_condition=passed,pending_condition=pending,fail_condition=failed),condition_overlap=pending and failed,overlap_note='Both literal conditions are reported. A hard-group failure is present; automatic pass is false under either reading. No threshold or test protocol is changed.',new_start_goal=dict(total=sum(r['new_start_goal']for r in rows),reached=sum(r['new_start_goal']and r['reached']for r in rows)),d_min_mm=min(r['d_min_mm']for r in rows),contacts=sum(r['contacts']for r in rows),continuations=sum(r['continuations']for r in rows),no_progress_holds=Counter('none_reported'if r['last_hold_event']is None else r['last_hold_event']['fields']['event']for r in rows if r['cause']=='规划器无进展'))
    save(OUT/'P1'/(cohort+'_summary.json'),output);print('DEVELOPMENT_SUMMARY',cohort,reached,'/10 hard',hard_reached,'/',len(hard),label,flush=True);return output
if __name__=='__main__':development(__import__('sys').argv[1]if len(__import__('sys').argv)>1 else'GEN')
