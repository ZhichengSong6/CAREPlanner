"""Constructive identity proof plus same-input GCDF replay, no live reruns.

Independent ROS traces are not asserted to have identical callback order.
The diagnostic uses exactly the same actor bytes and decision parameters;
its additional work is postclosed evidence binding outside those actors.
"""
import ast,importlib.util,math,types
from common31 import *
TAGS=['c641pc019e1retry4','c641dg04019e1retry2']
def load(name,p):
    sp=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m
def expression(p):
    tree=ast.parse(p.read_text());fn=next(n for n in ast.walk(tree)if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))and n.name=='_final_gcdf_batch_cb');node=next(n for n in ast.walk(fn)if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='gcdf_safe'for t in n.targets));return compile(ast.fix_missing_locations(ast.Expression(node.value)),str(p),'eval')
def run():
    rt=[];records=[];envs=[];sources=[];controllers=[]
    for tag in TAGS:
        folder=OUT/'windows'/tag;p=json.loads((folder/'prepared.json').read_text());private=Path(p['folder']);runtime=private/'baseline/fixed/runtime';m=json.loads((OUT/'c'/json.loads(Path(p['environment']['CARE_ROUND25_REGISTRATION_FILE']).read_text())['rows'][p['index']]['native_record']).read_text());assert p['native_manifest_sha256']=='34d54e811a44e36443ff3a85fc7a8c4f3483f9dc8726c7cebb901ededcae6fe9'
        source_rows=[]
        for rel,h in m['changed_sources'].items():source_rows.append(dict(relative=rel,sha256=sha(runtime/rel),registered_template_sha256=h,registered_auxiliary_installation_transform=sha(runtime/rel)!=h))
        for rel,r in m['binaries'].items():assert sha(runtime/rel)==r['sha256'],rel
        assert sha(runtime/'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt')=='4f395926fa79c29474be8748cef4733ec400d155cd8fadb76c632c2838864002'
        controller=json.loads((folder/'controller_fingerprint.json').read_text());assert controller['qualified'];controllers.append(controller['actual_fingerprint'])
        native=json.loads((private/'baseline/runs'/(tag+'.json')).read_text());env={k:v.replace(str(private),'$PRIVATE').replace(tag,'$TAG')if isinstance(v,str)else v for k,v in native['actual_environment'].items()};envs.append(env);sources.append(source_rows);rt.append(runtime)
        records.append([json.loads(l)for l in(OUT/'decision_audit'/tag/'final_gcdf_evidence.jsonl').open()])
    assert sources[0]==sources[1];assert controllers[0]==controllers[1]=='eb5c9ab81f15e46b4464e00e53ab278527ca4ac928937d2fb01bf8ba11df6edd'
    differences=[k for k in set(envs[0])|set(envs[1])if envs[0].get(k)!=envs[1].get(k)];allowed={'CARE_REHEARSAL_KIND','CARE_ROUND11_NATIVE_BUILD','CARE_ROUND25_COHORT','CARE_ROUND25_REGISTRATION_FILE'};assert set(differences)<=allowed
    # These metadata names cannot be read by the registered production actors.
    for r in sources[0]:
        text=(rt[0]/r['relative']).read_text()
        for k in differences:assert k not in text,'Operational key unexpectedly used by actor '+k
    expr=[expression(p/'src/egocentric_arm_planner/scripts/optimized_trajectory_continuity_node.py')for p in rt];helpers=[load('_occupied_'+str(i),p/'src/egocentric_arm_planner/scripts/occupied_clearance.py')for i,p in enumerate(rt)];assert sha(rt[0]/'src/egocentric_arm_planner/scripts/occupied_clearance.py')==sha(rt[1]/'src/egocentric_arm_planner/scripts/occupied_clearance.py')
    count=0;diffs=0;geometry_diffs=0;safe=0
    for r in records[0]+records[1]:
        n=r['num_pairs'];sources_type=r['source_type'];ds=r['distance'];msg=types.SimpleNamespace(num_pairs=n,source_type=sources_type,approx_body_clearance_m=r['approx_body_clearance_m']);soft=r['diagnostic']['research_soft_unknown'];hard=[d for d,s in zip(ds,sources_type)if s==1]if soft else ds;minimum=min(hard)if hard else math.inf;assert minimum==r['diagnostic']['hard_occupied_learned_min_d'];out=[]
        assert r['diagnostic'].get('geometric_restore')is None,'Replay requires explicit geometric-override handling'
        for e,h in zip(expr,helpers):
            indices,geo=h.occupied_violations(msg,.05,0.);geometry_diffs+=indices!=r['occupied_violations']or geo!=r['minimum_occupied_volume_m'];scope=dict(malformed=r['malformed'],geometry_unsafe=indices,msg=msg,hard_min_d=minimum,self=types.SimpleNamespace(final_gcdf_safety_margin=r['learned_threshold']));out.append(bool(eval(e,{'__builtins__':{'int':int}},scope)))
        diffs+=out[0]!=out[1];safe+=out[0];count+=1
    assert diffs==0 and geometry_diffs==0
    result=dict(qualified=True,wall_ns=time.time_ns(),method='Constructive production identity and identical-input final-GCDF predicate replay; no claim of identical independent live ROS callback ordering',native_manifest_sha256='34d54e811a44e36443ff3a85fc7a8c4f3483f9dc8726c7cebb901ededcae6fe9',registered_actor_source_files=len(sources[0]),all_actor_source_bytes_equal=True,all_native_binaries_same_registered_frozen_build=True,decision_parameters_equal=True,operational_metadata_differences=sorted(differences),metadata_not_read_by_registered_actors=True,native_capture_enabled_in_both=True,source_window_batch_counts=[len(r)for r in records],identical_input_GCDF_decisions=count,GCDF_decision_differences=diffs,native_occupied_geometry_replay_differences=geometry_diffs,safe_decisions=safe,unreplayed_scope='Separate live message callback ordering and command timestamps differ naturally across independent runs and are not relabeled as identical. No production action/code/config was added by the diagnostic; only postclosed retained evidence indexing differs.',source_sha256=sha(__file__))
    save(OUT/'P3/equivalence.json',result);print('DIAG_PRODUCTION_IDENTITY_AND_SAME_INPUT_REPLAY_PASS',count,flush=True)
if __name__=='__main__':run()
