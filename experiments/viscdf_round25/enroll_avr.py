"""Freeze only audited AV-R Python changes over the immutable C3 runtime."""
import copy,shutil,subprocess
from runtime_common import *

def run(revision='',smoke_name='AVR_adapter.json'):
    basefile=OUT/'c/native_F0L_round25.json';base=json.loads(basefile.read_text())
    audit=json.loads((OUT/'DA/round25_supplement.json').read_text())
    smoke_file=OUT/'checks'/smoke_name;smoke=json.loads(smoke_file.read_text())
    if not audit['qualified']or not smoke['passed']:raise RuntimeError('AV-R not audited/tested')
    suffix=''if not revision else'_'+revision
    tree=TMP/('AV-R_deploy'+suffix)/'tree';tree.parent.mkdir(exist_ok=True)
    if tree.exists():raise RuntimeError('Never mutate an enrolled runtime')
    subprocess.run(['cp','-al',base['source_tree'],str(tree)],check=True)
    for r in audit['files']:
        rel=r['file'];src=WORKTREE/rel;dst=tree/rel
        if sha(src)!=r['sha256']:raise RuntimeError('Source changed since audit')
        temporary=dst.with_name(dst.name+'.round25new');shutil.copy2(src,temporary);os.replace(temporary,dst)
    value=copy.deepcopy(base);value.update(source_tree=str(tree),round25_stack='AV-R',
        parent_F0L_manifest_sha256=sha(basefile),AVR_audit_sha256=sha(OUT/'DA/round25_supplement.json'),
        AVR_smoke_sha256=sha(smoke_file),AVR_smoke_file=str(smoke_file),revision=revision)
    for r in audit['files']:value['changed_sources'][r['file']]=r['sha256']
    for rel,wanted in value['changed_sources'].items():
        if sha(tree/rel)!=wanted:raise RuntimeError('Frozen AV-R manifest differs '+rel)
    native=tree.parent/'native';native.mkdir(exist_ok=True)
    planner=Path(value['binaries']['devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node']['file'])
    (native/planner.name).symlink_to(planner)
    output=OUT/'c'/('native_AV-R_round25'+suffix+'.json');save(output,value)
    save(OUT/'qualification/AVR_SEMANTICS.json',dict(qualified=True,source_audit_sha256=value['AVR_audit_sha256'],
        smoke_sha256=value['AVR_smoke_sha256'],uniform_joint_limits=True,candidate_cap=4,full_filter_cap=4,
        no_VisCDF_loads_or_queries=True,body_collision_stage='Unchanged downstream SCP/final audit',
        native_diagnostic_channels='Signed Boolean native FOV/LOS predicates, never labeled CDF predictions'))
    print('AV-R enrolled',sha(output),flush=True)

if __name__=='__main__':run()
