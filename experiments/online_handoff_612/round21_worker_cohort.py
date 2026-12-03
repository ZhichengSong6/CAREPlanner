"""Fork only the not-yet-armed LV4 cohort for its interpreter ABI correction."""
import copy
from pathlib import Path
from round21_protocol import stage,W
from run_round8_regression import load,save,immutable,digest
from round11_sources import copy_tree
from round21_build import atomic_copy

def prepare(root):
 out=stage(root);base=root/'.runtime_tmp/c631_build/LV4';folder=root/'.runtime_tmp/c631_build/LV4_oracle_worker';tree=folder/'tree';rel='src/care_visibility_cdf/scripts/global_view_search.py';worker=W/'experiments/online_handoff_612/round21_view_worker.py';hashes={rel:digest(W/rel),'worker':digest(worker)};receipt=folder/'registration.json'
 if receipt.exists():
  if load(receipt)['files']!=hashes:raise ValueError('Oracle worker cohort source changed')
 else:
  if any(r.get('armed') and r['registered'].get('lv4') for p in out.glob('*/attempts/*.json') for r in load(p)):raise ValueError('Cannot alter an exposed LV4 cohort')
  folder.mkdir(parents=True,exist_ok=True)
  if not tree.exists():copy_tree(base/'tree',tree)
  atomic_copy(W/rel,tree/rel)
  if not (folder/'native').exists():(folder/'native').symlink_to(base/'native',target_is_directory=True)
  safety=folder/'safety';safety.mkdir(exist_ok=True);data=copy.deepcopy(load(base/'safety/build.json'));data['sources'][rel]=hashes[rel];save(safety/'build.json',data)
  for name in data['binaries']:
   if not (safety/name).exists():(safety/name).symlink_to(base/'native'/name)
  if not (tree/'round3_sources.json').exists():atomic_copy(base/'tree/round3_sources.json',tree/'round3_sources.json')
  manifest=load(tree/'round3_sources.json');manifest['files'][rel]=hashes[rel];save(tree/'round3_sources.json',manifest)
  native=copy.deepcopy(load(out/'c/native.json'));native.update(source_tree=str(tree),tracking_base_tree=str(tree));native['changed_sources'][rel]=hashes[rel];native['read_only_oracle_worker']=dict(file=str(worker),sha256=hashes['worker'],python='/usr/bin/python3',authority='No actuator, ROS publisher, monitor or audit authority')
  save(out/'c/native_lv4_worker.json',native);immutable(receipt,dict(files=hashes,native_binaries_unchanged=True,reason='Unarmed LV4 import failed: Python3.10 Torch process imported Python3.8 protobuf through the offline oracle. Isolate only read-only proposal calculations; keep XR runtime tree and all native safety binaries immutable.'))
 directory=out/'windows_lv4_worker';original=load(out/'windows/preregistration.json');rows=[]
 for r in original['rows']:
  if r['group'] not in ('SMOKELV4','LV4'):continue
  row=dict(r,series=directory.name,runtime_build_dir=str(folder),native_record='native_lv4_worker.json',oracle_worker_revision=True)
  if r['group']=='SMOKELV4':row['group']='SMOKELV4W'
  rows.append(row)
 immutable(directory/'preregistration.json',dict(rows=rows,prospective_amendment=True,prior_registration_sha256=digest(out/'windows/preregistration.json'),prior_failed_unarmed='c631oldsmokelv4014e1',native_binaries_unchanged=True,reason='Isolated interpreter for read-only geometry proposal worker; all original native safety checks/timers unchanged. No LV4 formal exposure preceded this declaration.'))
 return directory
