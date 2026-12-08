"""Create a separate EtP proposal/decision overlay; frozen actors untouched."""
import argparse,ast,copy,shutil,subprocess,sys
from round26_common import *


def write_new(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.new')
    temp.write_bytes(data);os.replace(temp,path)


def build(version):
    parent=TMP/'EtP'/version;tree=parent/'tree'
    if parent.exists():raise RuntimeError('Never modify an enrolled EtP overlay; use a new build version')
    parent.mkdir(parents=True)
    base=json.loads((OUT/'c/native_F0L_scope2.json').read_text())
    subprocess.run(['cp','-al',base['source_tree'],str(tree)],check=True)
    changed=[];source=WORKTREE/'experiments/etp_round28'
    def put(relative,data,reason):
        if relative.endswith('.py'):ast.parse(data.decode())
        target=tree/relative;old=target.read_bytes()if target.exists()else None
        write_new(target,data)
        changed.append(dict(file=relative,sha256=sha(target),original_sha256=None if old is None else hashlib.sha256(old).hexdigest(),
            classification=reason,original_lines=None if old is None else len(old.splitlines()),new_lines=len(data.splitlines())))
    scripts='src/care_visibility_cdf/scripts/'
    rule=OUT/'ETP/receipt_rule.json';value=json.loads(rule.read_text())
    put(scripts+'etp_receipt_rules.py',('WAIT_LIMIT_WALL_S='+repr(value['wait_limit_wall_s'])+'\nRULE_SHA256='+repr(sha(rule))+'\n').encode(),
        'Immutable registered post-publication receipt binding and1s fallback wall deadline; original policy parameters unchanged')
    for name,out in [('native_adapter.py','etp_native_adapter.py'),('regime_adapter.py','etp_regime_adapter.py'),('oracle_gain.py','etp_oracle_gain.py')]:
        text=(source/name).read_text().replace('from oracle_gain import','from etp_oracle_gain import').replace('from a1_oracle import','from etp_geometry_oracle import')
        prefix='src/egocentric_arm_planner/scripts/'if name=='regime_adapter.py'else scripts
        put(prefix+out,text.encode(),'EtP-only decision/selection adapter; imported only by explicit default-off switch')
    put(scripts+'etp_policy.py',(WORKTREE/'experiments/viscdf_round28/etp_policy.py').read_bytes(),'Fixed32/64/.5/4/10s policy; no motion publisher')
    oracle=WORKTREE/'experiments/viscdf_round28/a1_oracle.py';text=oracle.read_text()
    before='from runtime_common import F0_SOURCE as WORKTREE, JOINTS, FRAMES, sha, TMP'
    if text.count(before)!=1:raise RuntimeError('Unexpected oracle source import')
    text=text.replace(before,'from etp_geometry_paths import WORKTREE, JOINTS, FRAMES, TMP, sha').replace('a1_mesh.cpp','etp_mesh.cpp')
    put(scripts+'etp_geometry_oracle.py',text.encode(),'Exact O3 geometry with runtime-bound paths; no label rule change')
    mesh=WORKTREE/'experiments/viscdf_round28/a1_mesh.cpp'
    put(scripts+'etp_mesh.cpp',mesh.read_bytes(),'Byte-identical evaluator triangle ray implementation')
    import importlib.util
    spec=importlib.util.spec_from_file_location('etp_original_geometry_common',oracle.with_name('runtime_common.py'));module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    paths=('import hashlib,os\nfrom pathlib import Path\n'
        'WORKTREE=Path(__file__).resolve().parents[3]\n'
        'TMP=Path(os.environ["CARE_ETP_NATIVE_CACHE"])\n'
        'JOINTS='+repr(module.JOINTS)+'\nFRAMES='+repr(module.FRAMES)+'\n'
        'def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()\n')
    put(scripts+'etp_geometry_paths.py',paths.encode(),'Bind unchanged oracle to actual runtime URDF, meshes and offline-built library')
    online=scripts+'vbc_deadline_waypoint_online_node.py';text=(tree/online).read_text()
    before='        OnlineBlockerAwareAcquisitionWaypointNode()'
    if text.count(before)!=1:raise RuntimeError('Unexpected original selector entry point')
    after=('        if _env_bool("CARE_ETP_BASELINE",False):\n'
        '            from etp_native_adapter import selector_class\n'
        '            selector_class(OnlineBlockerAwareAcquisitionWaypointNode)()\n'
        '        else:\n'+'    '+before+'\n')
    put(online,text.replace(before,after.rstrip()).encode(),'Default-off EtP observation proposer; original F0 selector used in every other mode')
    manager='src/egocentric_arm_planner/scripts/c4_4_verified_regime_manager_node.py';text=(tree/manager).read_text()
    before='    C44VerifiedRegimeManager()'
    if text.count(before)!=1:raise RuntimeError('Unexpected original manager entry point')
    after=('    if os.environ.get("CARE_ETP_BASELINE","false")=="true":\n'
        '        from etp_regime_adapter import manager_class\n'
        '        manager_class(C44VerifiedRegimeManager)()\n'
        '    else:\n'+'    '+before+'\n')
    put(manager,text.replace(before,after.rstrip()).encode(),'Default-off task/exploration scheduling adapter. All original hold/audit/freshness/timer methods inherited.')
    cache=parent/'native_geometry';cache.mkdir()
    binary=cache/('care_a1_'+sha(mesh)[:20]+'.so')
    subprocess.run(['c++','-std=c++14','-O3','-shared','-fPIC','-fopenmp',str(tree/scripts/'etp_mesh.cpp'),'-lassimp','-o',str(binary)],check=True)
    native=parent/'native';native.mkdir()
    planner=Path(base['binaries']['devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node']['file'])
    (native/planner.name).symlink_to(planner)
    manifest=copy.deepcopy(base);manifest.update(source_tree=str(tree),mode='EtP',round26_EtP_version=version,
        parent_manifest_sha256=sha(OUT/'c/native_F0L_scope2.json'),EtP_native_cache=str(cache),
        EtP_geometry_library=dict(file=str(binary),sha256=sha(binary)),EtP_parameters_sha256=sha(OUT/'ETP/preregistration.json'))
    manifest['changed_sources'].update({r['file']:r['sha256']for r in changed})
    destination=OUT/'c'/('native_EtP_'+version+'.json');save(destination,manifest)
    save(OUT/'ETP/builds'/(version+'.json'),dict(manifest=str(destination),manifest_sha256=sha(destination),
        changes=changed,planner_binary_unchanged=True,controller_binary_unchanged=True,
        safety_audit_sources_unchanged_except_manager_entry_point=True,qualified=False,
        pending='Adapter fixtures, native safety-method identity proof, separate audit and R-EtP'))
    print('EtP overlay built',version,'unqualified',flush=True)


if __name__=='__main__':
    from host_control import paused_GEN
    p=argparse.ArgumentParser();p.add_argument('version');a=p.parse_args()
    with paused_GEN('Offline isolated EtP overlay build, no Gazebo'):
        with allocation('EtP-only overlay and identical triangle library'):build(a.version)
