"""Reuse the unchanged accepted F0L production snapshot for GEN development."""
import copy,shutil
from runtime_common import *

def run():
    source=R24/'c/native_F0L_heartbeat_c3_round24.json'
    if not source.exists():
        active=json.loads((R24/'windows/active_deployment_registration.json').read_text());reg=json.loads(Path(active['file']).read_text());row=next(r for r in reg['rows']if r['report_stack']=='AV-N');source=R24/'c'/row['native_record']
    old=json.loads(source.read_text());tree=Path(old['source_tree'])
    for rel,wanted in old['changed_sources'].items():
        if sha(tree/rel)!=wanted:raise RuntimeError('Accepted F0L source changed '+rel)
    for entry in old['binaries'].values():
        if sha(entry['file'])!=entry['sha256']:raise RuntimeError('Accepted F0L binary changed')
    library=ROOT/'.runtime_tmp/viscdf_round23/libstock_output_gate.so';target=TMP/'libstock_output_gate.so'
    if not target.exists():shutil.copy2(library,target)
    if sha(target)!=sha(library):raise RuntimeError('Passive stock audit changed')
    value=copy.deepcopy(old);value.update(round25_stack='F0L',inherited_manifest=str(source),inherited_manifest_sha256=sha(source),
           passive_stock_audit=dict(file=str(target),sha256=sha(target),stock_controller_replaced=False))
    receipt=OUT/'c/native_F0L_round25.json'
    if receipt.exists():
        if json.loads(receipt.read_text())!=value:raise RuntimeError('F0L enrollment changed')
    else:save(receipt,value)
    deploy=TMP/'F0L_deploy';deploy.mkdir(exist_ok=True)
    if not(deploy/'tree').exists():(deploy/'tree').symlink_to(tree,target_is_directory=True)
    (deploy/'native').mkdir(exist_ok=True);planner=Path(value['binaries']['devel/lib/egocentric_arm_planner/local_sparse_scp_planner_node']['file']);link=deploy/'native'/planner.name
    if not link.exists():link.symlink_to(planner)
    save(OUT/'build/stock_output_gate.json',dict(file=str(target),sha256=sha(target),source=str(library),passive_only=True))
    save(OUT/'qualification/DA.json',dict(qualified=True,scope='F0L production sources and binaries byte-identical to accepted C3; new scoped launch/evidence and generated-scene adapters audited separately before rehearsal.',
         inherited_manifest_sha256=sha(source),source_tree=str(tree),production_changes=0,component_release=False))
    print('F0L unchanged production enrolled',sha(receipt),flush=True)

if __name__=='__main__':run()
