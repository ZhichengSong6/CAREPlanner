"""Immutable task deployment from the qualified P3 actors; never starts ROS.

Unchanged archived source/weights share immutable inodes. Every changed source
is installed by atomic replacement, so no F0L/AV cohort inode is modified.
"""
import copy,json,os,shutil,subprocess
from round24_common import *

def run():
    from tb2_runtime import qualified_build
    final=qualified_build();key=sha(OUT/'P3/final_build.json');root=TMP/('P3_task_'+key[:16]);snapshot=root/'tree'
    source=TMP/'AV_heartbeat_c3/tree';audit=json.loads((OUT/'DA/P3_supplement.json').read_text())
    if not audit['qualified']:raise RuntimeError('P3 incremental source audit missing')
    if not snapshot.exists():
        root.mkdir(exist_ok=True);subprocess.run(['cp','-al',str(source),str(snapshot)],check=True)
        for record in audit['files']:
            path=WORKTREE/record['file'];dest=snapshot/record['file'];dest.parent.mkdir(parents=True,exist_ok=True)
            if sha(path)!=record['sha256']:raise RuntimeError('Audited production source changed')
            temporary=dest.with_name(dest.name+'.p3_new');shutil.copy2(path,temporary);os.replace(temporary,dest)
    sources={str(p.relative_to(snapshot)):sha(p)for sub in ('src','scripts')for p in(snapshot/sub).rglob('*')if p.is_file()and p.suffix in('.py','.cpp','.hpp','.h','.yaml','.launch','.urdf','.xml','.bash','.sh')}
    base=json.loads((OUT/'c/native_AV-N_heartbeat_c3.json').read_text())
    replacement={'trajectory_execution_manager_node':'tracker','trajectory_vbc_selector_temporal_cluster_node':'selector'}
    common=copy.deepcopy(base);common.update(source_tree=str(snapshot),round24_stack='TB2_same_final_code_S1_flag_only',changed_sources=sources,source_audit_sha256=sha(OUT/'DA/P3_supplement.json'),final_build_sha256=key)
    common.pop('passive_stock_audit',None)
    common['stock_output_guard']=dict(final['actors']['stock_gate'],stock_controller_replaced=False)
    for rel,entry in common['binaries'].items():
        name=Path(rel).name
        if name in replacement:
            actor=final['actors'][replacement[name]];entry.update(file=actor['file'],sha256=actor['sha256'])
        if sha(entry['file'])!=entry['sha256']:raise RuntimeError('Task binary mismatch '+rel)
    for mode in ('F+M','F+'):
        record=OUT/'c'/('native_'+mode+'_tb2_'+key[:16]+'.json')
        if record.exists()and json.loads(record.read_text())!=common:raise RuntimeError('Frozen task native manifest changed')
        save(record,common);deploy=TMP/(mode+'_tb2_'+key[:16]);deploy.mkdir(exist_ok=True)
        if not(deploy/'tree').exists():(deploy/'tree').symlink_to(snapshot,target_is_directory=True)
        (deploy/'native').mkdir(exist_ok=True)
        for rel,binary in common['binaries'].items():
            dest=deploy/'native'/Path(rel).name
            if not dest.exists():dest.symlink_to(binary['file'])
    base_registration=OUT/'windows/active_deployment_registration.json'
    previous=json.loads(Path(json.loads(base_registration.read_text())['file']).read_text())
    for row in previous['rows']:
        mode=row['report_stack']
        if mode in ('F+M','F+'):
            row.update(runtime_build_dir=str(TMP/(mode+'_tb2_'+key[:16])),native_record='native_'+mode+'_tb2_'+key[:16]+'.json')
    registered=OUT/'windows'/('deployment_registration_tb2_'+key[:16]+'.json')
    if registered.exists()and json.loads(registered.read_text())!=previous:raise RuntimeError('TB2 deployment registration changed')
    save(registered,previous);save(base_registration,dict(file=str(registered),sha256=sha(registered),reason='Qualified same-final TB2 deployment; all task identities/seeds/order remain fixed'))
    print('Qualified TB2 task deployment enrolled',key,flush=True)

if __name__=='__main__':
    with allocation('freeze qualified TB2 task source deployment'):run()
