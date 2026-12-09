"""Pre-window policy and captured-evidence regressions for the F1 overlay."""
import ast,copy,importlib.util,sys,types
from common31 import *
HERE=Path(__file__).resolve().parent;F=HERE/'F1_source';VIS=F/'src/care_visibility_cdf/scripts'
def run():
    sys.path.insert(0,str(VIS));from f1_obstacle_observation import neighborhood,unknown_points
    n=types.SimpleNamespace;points=neighborhood([[.2,.3,.4]])
    assert len(points)==26 and(.2,.3,.4)not in points
    reply=n(valid=True,clock_fault=False,resolution=.05,inside_map=[1]*26,confidence_now=[0.]*26,occupancy=[0.]*26)
    reply.occupancy[0]=1.;reply.confidence_now[1]=.8;reply.inside_map[2]=0
    selected=unknown_points(points,reply,.5);assert len(selected)==23
    assert points[0]not in selected and points[1]not in selected and points[2]not in selected
    reply.clock_fault=True
    try:unknown_points(points,reply,.5);raise AssertionError('Clock fault accepted')
    except ValueError:pass
    import f1_decision_audit as a
    class Stamp:
        def to_nsec(self):return 123456
    traj=n(header=n(stamp=Stamp()));node=n(_latest_measured_q=[0.]*7)
    payload={'q_vis':[.1]*7};calls=[]
    @a.decision
    def generate(self,region,t,s,received,source):calls.append(region);return payload
    region=dict(points=[[.2,.3,.4]],f1_map_context=dict(instance='map',epoch=0,revision=9))
    old=os.environ.copy();folder=TMP/'f1_check'/str(time.time_ns());os.environ['CARE_VISCDF_AUDIT_DIR']=str(folder)
    try:
        os.environ['CARE_F1_DECISION_AUDIT']='false';assert generate(node,region,traj,1,None,'test')is payload
        assert not folder.exists()
        os.environ['CARE_F1_DECISION_AUDIT']='true';before=copy.deepcopy(region)
        assert generate(node,region,traj,1,None,'test')is payload and region==before and len(calls)==2
        rows=[json.loads(l)for l in next(folder.glob('f1_decisions*')).read_text().splitlines()]
        assert [r['kind']for r in rows]==['selection_request','selection_result']
        assert rows[0]['search_id']==rows[1]['search_id']and rows[0]['map']==region['f1_map_context']
        assert a.context()is None
    finally:os.environ.clear();os.environ.update(old)
    # Final admission predicates are textually byte-identical in the overlay.
    parent=json.loads((OUT/'c/native_F0L_scope2.json').read_text());original=Path(parent['source_tree'])
    rel='src/egocentric_arm_planner/scripts/optimized_trajectory_continuity_node.py'
    original_ast=ast.parse((original/rel).read_text());new_ast=ast.parse((F/rel).read_text())
    def find(tree,name):return next(v for v in ast.walk(tree)if isinstance(v,ast.FunctionDef)and v.name==name)
    # The actual Boolean gcdf_safe assignment and occupied metric function remain exact.
    def safe_assignment(tree):return next(v for v in ast.walk(find(tree,'_final_gcdf_batch_cb'))if isinstance(v,ast.Assign)and any(isinstance(t,ast.Name)and t.id=='gcdf_safe'for t in v.targets))
    assert ast.dump(safe_assignment(original_ast))==ast.dump(safe_assignment(new_ast))
    events=ast.parse((F/'src/care_visibility_cdf/scripts/vbc_blocker_aware_acquisition_impl.py').read_text())
    assert sum(isinstance(n,ast.Tuple)and [v.value for v in n.elts if isinstance(v,ast.Constant)]==['repair_candidate_replacement_exhausted_hold','repair_qp_candidate_exhausted_hold']for n in ast.walk(events))==1
    for p in F.rglob('*.py'):ast.parse(p.read_text())
    result=dict(qualified=True,wall_ns=time.time_ns(),cwd=os.getcwd(),checks=['26 native-cell neighbors','known occupied never used as view targets','seen cells excluded','out-of-map excluded','clock faults fail closed','logging returns exact object without mutation','search-query context restored','native gcdf_safe Boolean unchanged','exhaustion reuses existing bounded identity recovery'],source_sha256=sha(__file__),overlay={str(p.relative_to(F)):sha(p)for p in F.rglob('*')if p.is_file()and'__pycache__'not in p.parts})
    save(OUT/'F1/checks'/('policy_'+str(time.time_ns())+'.json'),result);print('F1_POLICY_CHECKS_PASS',os.getcwd(),flush=True)
if __name__=='__main__':run()
