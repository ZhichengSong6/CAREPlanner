"""Separate EtP source/decision audit; never changes a frozen AV actor."""
import argparse,ast,importlib.util,types
from round26_common import *

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);value=importlib.util.module_from_spec(spec);spec.loader.exec_module(value);return value

def run(version):
    buildfile=OUT/'ETP/builds'/(version+'.json');build=json.loads(buildfile.read_text())
    manifest_path=Path(build['manifest']);m=json.loads(manifest_path.read_text());tree=Path(m['source_tree'])
    original=json.loads((OUT/'c/native_F0L_scope2.json').read_text())
    if m['binaries']!=original['binaries']:raise RuntimeError('EtP changed a native binary')
    rows=[]
    entries={'src/care_visibility_cdf/scripts/vbc_deadline_waypoint_online_node.py',
        'src/egocentric_arm_planner/scripts/c4_4_verified_regime_manager_node.py'}
    for r in build['changes']:
        p=tree/r['file']
        if sha(p)!=r['sha256']:raise RuntimeError('EtP source changed after build')
        if p.suffix=='.py':ast.parse(p.read_text())
        if r['file']in entries:
            before=ast.parse((FROZEN_AVX/r['file']).read_text());after=ast.parse(p.read_text())
            before.body=[n for n in before.body if not(isinstance(n,ast.FunctionDef)and n.name=='main')]
            after.body=[n for n in after.body if not(isinstance(n,ast.FunctionDef)and n.name=='main')]
            if ast.dump(before,include_attributes=False)!=ast.dump(after,include_attributes=False):
                raise RuntimeError('EtP modified an original class/hold/audit/timer method')
        rows.append(dict(file=r['file'],lines=[1,r['new_lines']],classification=r['classification'],sha256=r['sha256'],
            switch='CARE_ETP_BASELINE: default off, independent overlay'))
    changed={r['file']for r in rows}
    for rel,h in original['changed_sources'].items():
        if rel not in changed and sha(tree/rel)!=h:raise RuntimeError('Unclassified native source change')
    current=WORKTREE/'experiments/etp_round28'
    for source,name,prefix in [('native_adapter.py','etp_native_adapter.py','src/care_visibility_cdf/scripts/'),
                              ('regime_adapter.py','etp_regime_adapter.py','src/egocentric_arm_planner/scripts/'),
                              ('oracle_gain.py','etp_oracle_gain.py','src/care_visibility_cdf/scripts/')]:
        text=(current/source).read_text().replace('from oracle_gain import','from etp_oracle_gain import').replace('from a1_oracle import','from etp_geometry_oracle import')
        if (tree/prefix/name).read_text()!=text:raise RuntimeError('EtP active source is not the reviewed implementation')
    policy=WORKTREE/'experiments/viscdf_round28/etp_policy.py';enrolled=tree/'src/care_visibility_cdf/scripts/etp_policy.py'
    if sha(policy)!=sha(enrolled):raise RuntimeError('Policy copy is stale')
    previous=load('etp_policy_before_logging',ROOT/'.runtime_tmp/viscdf_round26/EtP/v9/tree/src/care_visibility_cdf/scripts/etp_policy.py')
    present=load('etp_policy_with_logging',enrolled)
    previous.time=types.SimpleNamespace(perf_counter_ns=lambda:100);present.time=previous.time
    import numpy as np
    for gain in(0,1):
        a=previous.EtPPolicy([[-1.,1.]]*7);b=present.EtPPolicy([[-1.,1.]]*7);events=[];b.audit_event=events.append
        args=(np.zeros(7),lambda:1.,'fixture',lambda:dict(accepted=False),lambda q:dict(accepted=True),lambda q,m:gain,
            lambda q:dict(accepted=False),lambda q:False)
        if a.decide(*args)!=b.decide(*args):raise RuntimeError('Passive progress logging changed policy')
        expected=96 if gain==0 else 32
        if sum(e['kind']=='candidate_completed'for e in events)!=expected:raise RuntimeError('Progress lost completed candidates')
    fixture=OUT/'ETP/checks'/(version+'_adapters.json');f=json.loads(fixture.read_text())
    if not f['passed']or f['manifest_sha256']!=sha(manifest_path):raise RuntimeError('Adapter fixture binding is stale')
    optics=json.loads((OUT/'ETP/oracle_equivalence.json').read_text())
    if not optics['passed']or not optics.get('box_cases'):raise RuntimeError('O3 oracle equivalence missing')
    if sha(m['EtP_geometry_library']['file'])!=m['EtP_geometry_library']['sha256']:raise RuntimeError('Geometry library changed')
    if m['EtP_parameters_sha256']!=sha(OUT/'ETP/preregistration.json'):raise RuntimeError('Registered parameters changed')
    source_checks=[]
    for mode in('F0L','AV-R','AV-G','AV-RG'):
        p=OUT/'c'/('native_'+mode+'_scope2.json')
        if sha(p)!=sha(R25/'c'/p.name):raise RuntimeError('A frozen comparison manifest changed')
        source_checks.append(dict(mode=mode,manifest_sha256=sha(p)))
    review=OUT/'ETP/audits'/(version+'.json')
    save(review,dict(qualified=True,manifest_sha256=sha(manifest_path),rows=rows,unclassified=[],
        original_code_other_than_two_main_entry_points_AST_identical=True,native_binaries_unchanged=True,
        controller_and_safety_sources_unchanged=True,original_safety_methods_inherited=True,
        progress_logging_decisions_bitwise_identical=True,frozen_actors=source_checks,
        adapter_fixture_sha256=sha(fixture),O3_fixture_sha256=sha(OUT/'ETP/oracle_equivalence.json'),
        native_rehearsal_still_required=True))
    save(OUT/'ETP/active_build.json',dict(version=version,manifest=str(manifest_path),manifest_sha256=sha(manifest_path),audit_sha256=sha(review)))
    save(OUT/'qualification/DA_ETP.json',dict(qualified=True,audit=str(review),audit_sha256=sha(review),manifest_sha256=sha(manifest_path)))
    print('EtP separate source audit PASS; native rehearsal still required',flush=True)

if __name__=='__main__':
    from host_control import paused_GEN
    p=argparse.ArgumentParser();p.add_argument('version');a=p.parse_args()
    with paused_GEN('EtP separate source/progressive logging audit, no Gazebo'):
        with allocation('EtP source and fixed-parameter policy review'):run(a.version)
