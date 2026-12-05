"""Immutable F0L/AV science snapshot; later F+ edits cannot change its cohort."""
import copy,json,shutil
from round24_common import *

def run():
    audit=json.loads((OUT/'DA/round24_supplement.json').read_text())
    if not audit['qualified']:raise RuntimeError('Source audit missing')
    snapshot=TMP/'F0L_science/tree'
    if not snapshot.exists():
        snapshot.mkdir(parents=True)
        for sub in ('src','scripts'):shutil.copytree(WORKTREE/sub,snapshot/sub,symlinks=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
        for name in ('CMakeLists.txt','package.xml'):
            if (WORKTREE/name).is_file():shutil.copy2(WORKTREE/name,snapshot/name)
    sources={str(p.relative_to(snapshot)):sha(p) for sub in ('src','scripts') for p in (snapshot/sub).rglob('*') if p.is_file() and p.suffix in ('.py','.cpp','.hpp','.h','.yaml','.launch','.urdf','.xml','.bash','.sh')}
    for rel,digest in sources.items():
        if sha(WORKTREE/rel)!=digest:raise RuntimeError('Existing snapshot differs from present source; do not overwrite '+rel)
    base=json.loads((R23/'c/native_F0L_c2.json').read_text())
    replacements={
        'trajectory_vbc_selector_temporal_cluster_node':OUT/'TB2/native_build/trajectory_vbc_selector_temporal_cluster_node.json',
        'confidence_map_node':OUT/'TB2/native_build/confidence_map_node.json'}
    d=copy.deepcopy(base);d.update(source_tree=str(snapshot),round24_stack='F0L_AV_same_code',changed_sources=sources,source_audit_sha256=sha(OUT/'DA/round24_supplement.json'))
    for rel,entry in d['binaries'].items():
        if Path(rel).name in replacements:
            b=json.loads(replacements[Path(rel).name].read_text())
            if sha(b['file'])!=b['sha256']:raise RuntimeError('Unenrolled native artifact')
            for dependency,wanted in b['source_dependencies'].items():
                if sha(dependency)!=wanted:raise RuntimeError('Native dependency changed after compile '+dependency)
            if any(token in name for name in b['source_dependencies'] for token in ('brake_bound_b3','brake_table_b3','brake_safety_b3','brake_safety_monitor_b3')):raise RuntimeError('B3 reachable')
            entry.update(file=b['file'],sha256=b['sha256'])
        if sha(entry['file'])!=entry['sha256']:raise RuntimeError('Frozen dependency changed '+rel)
    audit_library=ROOT/'.runtime_tmp/viscdf_round23/libstock_output_gate.so';target=TMP/'libstock_output_gate.so'
    if not target.exists():shutil.copy2(audit_library,target)
    if sha(target)!=sha(audit_library):raise RuntimeError('Passive stock audit differs')
    d['passive_stock_audit']=dict(file=str(target),sha256=sha(target),stock_controller_replaced=False)
    save(OUT/'build/stock_output_gate.json',dict(file=str(target),sha256=sha(target),source_build=str(R23/'build/stock_output_gate.json'),byte_identical_to_round23=True,controller_replaced=False,scope='Passive emitter timing only; S3 disabled in F0L/AV'))
    for mode in ('F0L','AV-N','AV-A'):
        dest=OUT/'c'/('native_'+mode+'_round24.json')
        if dest.exists():
            if json.loads(dest.read_text())!=d:raise RuntimeError('Immutable mode enrollment changed')
        else:save(dest,d)
        deploy=TMP/(mode+'_deploy');deploy.mkdir(exist_ok=True)
        if not (deploy/'tree').exists():(deploy/'tree').symlink_to(snapshot,target_is_directory=True)
        (deploy/'native').mkdir(exist_ok=True)
        planner=Path(d['binaries']['devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node']['file'])
        if not (deploy/'native'/planner.name).exists():(deploy/'native'/planner.name).symlink_to(planner)
    save(OUT/'c/observation_cohort.json',dict(modes=['F0L','AV-N','AV-A'],same_production_code=True,source_tree=str(snapshot),native_manifest_sha256=sha(OUT/'c/native_F0L_round24.json'),stock_controller=CONTROLLER,qualified_for_tasks=False))
    print('Immutable F0L/AV cohort enrolled; task/rehearsal gates remain separate')

if __name__=='__main__':run()
