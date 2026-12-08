"""Real retained-data regression plus fail-closed lineage counterexamples."""
import ast,copy,math,types,zipfile
import numpy as np
from round26_common import *
from native_filter_lineage import SelectedLineage
from native_filter_cover import recover
from native_filter_subset import describe


def run():
    folder=OUT/'windows/c636fl025e1';selected=[];filters={};sources=[]
    for p in sorted((folder/'viscdf_audit').glob('selected_*.jsonl')):
        selected.extend(json.loads(l)for l in p.open()if l.strip());sources.append(dict(file=str(p),sha256=sha(p)))
    for p in sorted((folder/'viscdf_audit').glob('filters_*.jsonl')):
        for line in p.open():
            r=json.loads(line);filters[(r['pid'],r['sequence'])]=r
        sources.append(dict(file=str(p),sha256=sha(p)))
    observer=SelectedLineage(filters);found={}
    for row in selected:
        binding=observer.observe(row)
        if binding is not None:found[row['selected_sequence']]=binding
    assert set(found)=={10,13}
    assert [r['sequence']for r in found[10]['producer_identities']]==[27,28]
    assert [r['sequence']for r in found[13]['producer_identities']]==[30,31]
    for number in(10,13):
        r=next(x for x in selected if x['selected_sequence']==number)
        assert recover(r,filters)is None and describe(r,filters)is None
    prior=next(x for x in selected if x['selected_sequence']==9)
    current=next(x for x in selected if x['selected_sequence']==10)
    failures=[]
    def denied(name,change):
        a,b,F=copy.deepcopy((prior,current,filters));change(a,b,F)
        lineage=SelectedLineage(F);lineage.observe(a)
        assert lineage.observe(b)is None,name
        failures.append(name)
    def edit(b,F,key,value):
        b['analytical_filters'][key]=value
        r=b['analytical_filters'];F[(r['pid'],r['sequence'])]=copy.deepcopy(r)
    def distal(a,b,F):
        b['q'][-1]+=.001;edit(b,F,'q',copy.deepcopy(b['q']))
    denied('different_distal_joint_despite_zero_mask',distal)
    def head(a,b,F):b['selected_sensor']+=1;edit(b,F,'sensor_id',b['selected_sensor'])
    denied('different_sensor_head',head)
    denied('different_joint_mask',lambda a,b,F:b['q_vis_joint_mask'].__setitem__(4,1.))
    def oid(a,b,F):
        b['observation_token']=b['observation_token'].replace('_8_','_9_');b['region_token']=b['region_token'].replace('_8_','_9_')
    denied('different_obligation',oid)
    def gap(a,b,F):
        b['selected_sequence']+=1;b['selection_event']='care_selection_audit_v1_%d_%d'%(b['pid'],b['selected_sequence'])
    denied('missing_intermediate_selected_state',gap)
    denied('future_carried_receipt',lambda a,b,F:edit(b,F,'monotonic_ns',b['monotonic_ns']+1))
    denied('negative_carried_LOS',lambda a,b,F:edit(b,F,'los_pass',False))
    denied('negative_carried_final',lambda a,b,F:edit(b,F,'final_pass',False))
    denied('unexplained_new_target',lambda a,b,F:b['points'].append([.45,.45,.45]))
    denied('missing_original_parent_receipt',lambda a,b,F:F.pop((a['pid'],a['analytical_filters']['sequence'])))
    denied('wrong_selected_identity',lambda a,b,F:b.update(selection_event='unbound'))
    def contradiction(a,b,F):
        r=copy.deepcopy(a['analytical_filters']);r.update(sequence=99999,monotonic_ns=(a['monotonic_ns']+b['monotonic_ns'])//2,los_pass=False,final_pass=False)
        F[(r['pid'],r['sequence'])]=r
    denied('intervening_negative_on_retained_target',contradiction)
    # Exercise the actual immutable F0 merge method, without constructing a
    # node, loading a model or creating any ROS endpoint.
    merge=FROZEN_AVX/'src/care_visibility_cdf/scripts/vbc_blocker_aware_acquisition_impl.py'
    tree=ast.parse(merge.read_text());method=next(n for n in ast.walk(tree)if isinstance(n,ast.FunctionDef)and n.name=='_update_matched_geometry_diagnostics')
    ns=dict(np=np,math=math,rospy=types.SimpleNamespace(Time=types.SimpleNamespace(now=lambda:types.SimpleNamespace(to_sec=lambda:1.)),logwarn_throttle=lambda *a:None))
    exec(compile(ast.Module(body=[method],type_ignores=[]),str(merge),'exec'),ns)
    node=types.SimpleNamespace(_cell_key=lambda p:tuple(np.rint(np.asarray(p)/.05).astype(int)),_safety_union_merge_count=0)
    matched=dict(id=8,points=np.asarray(prior['points']),centroid=np.mean(prior['points'],axis=0),q_vis=np.asarray(prior['q']).copy())
    before=matched['q_vis'].copy();region=dict(points=np.asarray(current['analytical_filters']['points']))
    ns[method.name](node,matched,region,'retained_real_fixture')
    assert np.array_equal(before,matched['q_vis'])
    from native_filter_lineage import points
    assert points(matched['points'])==points(current['points'])
    previous_packets=[]
    for path in sorted((OUT/'paper_windows/round26').glob('*.zip')):
        with zipfile.ZipFile(path)as z:
            S=[];F={}
            for name in sorted(z.namelist()):
                if name.startswith('window/viscdf_audit/selected_'):
                    S.extend(json.loads(l)for l in z.read(name).decode().splitlines()if l.strip())
                if name.startswith('window/viscdf_audit/filters_'):
                    for line in z.read(name).decode().splitlines():
                        r=json.loads(line);F[(r['pid'],r['sequence'])]=r
            old=json.loads(z.read('window/record_qualification.json'));assert old['qualified']
            lineage=SelectedLineage(F)
            for s in S:
                proof=lineage.observe(s)
                if s.get('filter_binding',{}).get('valid'):continue
                assert recover(s,F)is not None or describe(s,F)is not None or proof is not None,(path.name,s.get('selection_event'))
            previous_packets.append(dict(file=str(path),sha256=sha(path),selected_records=len(S)))
    save(OUT/'checks/native_filter_lineage.json',dict(passed=True,actual_unresolved_selections_before=2,
        actual_lineages=found,rejected_counterexamples=failures,previous_packet_regressions=previous_packets,
        immutable_F0_merge_function_executed=True,F0_merge_source=dict(file=str(merge),sha256=sha(merge),line=method.lineno,end_line=method.end_lineno),
        raw_inputs=sources,helper_sha256=sha(Path(__file__).with_name('native_filter_lineage.py')),
        no_new_ray_queries=True,no_model_calls=True,no_Gazebo=True,raw_rows_unchanged=True))
    print('Filter lineage PASS: actual10->[27,28],13->[30,31]; rejected',len(failures),'regression_packets',len(previous_packets),flush=True)


if __name__=='__main__':
    from host_control import paused_GEN
    with paused_GEN('Exact filter-lineage evidence and counterexamples; no task starts'):
        with allocation('Retained native selected-state lineage regression'):run()
