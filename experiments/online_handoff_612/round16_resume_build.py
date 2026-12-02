"""Rebuild checksum-recovered F sources after explicit runtime-cache deletion."""
import argparse,copy,shutil,subprocess
from pathlib import Path
import round11_build as build
from round11_sources import copy_tree
from run_round8_regression import STUDY,load,save,digest
from project_storage_budget import record

FUSION='tof_fusion_self_filter_node'
WORKER='cpp_forbidden_voxel_gpu_shadow_node'
ALL=[build.PLANNER,build.MAP,build.VBC,build.TRACK,build.QPW,FUSION,WORKER]

def runtime_helpers(root,tree):
 # Transitive Python support was absent from the old changed-file manifest.
 # Pin its last pre-round16 version explicitly; never overwrite a recovered file.
 out=root/STUDY/'612_round16';receipt=load(out/'resume/source_recovery.json')
 w=Path(__file__).resolve().parents[2]
 previous=out/'resume/additional_python_helpers.json'
 entries=load(previous) if previous.exists() else {};manifest=load(tree/'round3_sources.json')
 tracked=subprocess.check_output(['git','ls-tree','-r','--name-only','b8c4c9b','src'],cwd=w,text=True).splitlines()
 for rel in tracked:
  if not rel.endswith('.py') or (tree/rel).exists():continue
  if rel in receipt['found']:raise ValueError('Recovered helper disappeared: '+rel)
  dst=tree/rel;dst.parent.mkdir(parents=True,exist_ok=True)
  if dst.is_symlink():dst.unlink()
  dst.write_bytes(subprocess.check_output(['git','show','b8c4c9b:'+rel],cwd=w));dst.chmod(0o755)
  entries[rel]=dict(revision='b8c4c9b',sha256=digest(dst),reason='Absent transitive runtime module, restored from declared round16 baseline')
  manifest['files'][rel]=digest(dst)
 for name,revision,reason in [('handoff_schedule','380f5cb','certified_segment_times'),('repair_prefix_contract','67f5c11','chain_owner')]:
  rel='src/egocentric_arm_planner/scripts/'+name+'.py'
  if rel in receipt['found']:raise ValueError('Refusing to replace checksum-recovered helper')
  data=subprocess.check_output(['git','show',revision+':'+rel],cwd=w);(tree/rel).write_bytes(data)
  entries[rel]=dict(revision=revision,sha256=digest(tree/rel),reason='Continuity import requires '+reason+'; persistent611 helper predates that function')
  manifest['files'][rel]=digest(tree/rel)
 save(out/'resume/additional_python_helpers.json',entries)
 save(tree/'round3_sources.json',manifest)

def prepare(root,target):
 record(root,reserve=2_000_000_000,label='resume_build_before_'+target)
 out=root/STUDY/'612_round16';receipt=load(out/'resume/source_recovery.json')
 if receipt['missing'] or len(receipt['found'])!=receipt['required']:raise RuntimeError('Sources not fully checksum-recovered')
 old=load(out/'c/native_fixes.json');folder=root/'.runtime_tmp/c626_resume/G2_Round16_F_resume';tree=folder/'tree'
 stock=root/'outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime'
 if not tree.exists():
  copy_tree(stock,tree)
  for rel in receipt['found']:
   src=out/'resume/source_bytes'/rel;dst=tree/rel;dst.parent.mkdir(parents=True,exist_ok=True)
   if dst.is_symlink():dst.unlink()
   shutil.copy2(src,dst)
   if dst.suffix in ('.py','.sh','.bash'):dst.chmod(0o755)
  save(tree/'round3_sources.json',dict(revision='df2b99a+checksum-recovered-R16-F',native_sha256='',
       files={rel:digest(tree/rel) for rel in receipt['found']},additional_files=sorted(receipt['found'])))
 # The original manifest covered changed files, not every transitive include.
 # Restore only absent headers, never replace an existing recovered header.
 w=Path(__file__).resolve().parents[2];extra={}
 runtime_helpers(root,tree)
 for src in (w/'src').rglob('*'):
  if src.is_file() and src.suffix in ('.hpp','.h','.hh'):
   rel=src.relative_to(w);dst=tree/rel
   if not dst.exists():dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst);extra[str(rel)]=digest(dst)
 if extra:
  previous=load(out/'resume/additional_headers.json') if (out/'resume/additional_headers.json').exists() else {}
  previous.update(extra);save(out/'resume/additional_headers.json',previous)
 if target==build.TRACK:
  # The original F manifest retained a later deployed declaration, while its
  # actual tracker executable was the frozen H6/R8 tracker. Reproduce that
  # compiler input explicitly instead of silently upgrading the tracker.
  cpp='src/egocentric_arm_planner/src/trajectory_execution_manager.cpp'
  hdr='src/egocentric_arm_planner/include/egocentric_arm_planner/trajectory_execution_manager.hpp'
  data=subprocess.check_output(['git','show','65337ed:'+cpp],cwd=w);(tree/cpp).write_bytes(data)
  override=folder/'compile_headers/egocentric_arm_planner/trajectory_execution_manager.hpp';override.parent.mkdir(parents=True,exist_ok=True)
  override.write_bytes(subprocess.check_output(['git','show','65337ed:'+hdr],cwd=w))
  save(out/'resume/tracker_compile_inputs.json',dict(revision='65337ed',cpp_sha256=digest(tree/cpp),header_sha256=digest(override),
       retained_deployment_header_sha256=digest(tree/hdr),basis='Original F tracker path is c618_h6_safety_native; frozen H6 regression registry names65337ed.'))
 build.TARGETS[FUSION]=build.CMAP;build.TARGETS[WORKER]='care_collision_cdf'
 compiled=build.compile_target(root,folder,target)
 record_file=out/'c/native_resume.json'
 native=load(record_file) if record_file.exists() else copy.deepcopy(old)
 native.update(source_tree=str(tree),tracking_base_tree=str(tree),pipeline='G2_Round16_F_resume',recovered_source_manifest=str(out/'resume/source_recovery.json'))
 native['round16_f_sources']=list(dict.fromkeys([*native['round16_f_sources'],*load(out/'resume/additional_python_helpers.json')]))
 pkg=build.TARGETS[target];native['binaries']['devel/lib/'+pkg+'/'+target]=dict(file=str(folder/'native'/target),sha256=compiled['sha256'])
 save(record_file,native)
 manifest=load(tree/'round3_sources.json')
 if target==build.PLANNER:manifest['native_sha256']=compiled['sha256']
 save(tree/'round3_sources.json',manifest)
 if all((folder/'native'/name).is_file() for name in ALL):
  safety=folder/'safety';safety.mkdir(exist_ok=True)
  for name in (build.MAP,build.VBC,build.TRACK):
   dst=safety/name
   if not dst.exists():dst.symlink_to(folder/'native'/name)
  save(safety/'build.json',dict(binaries={name:digest(folder/'native'/name) for name in (build.MAP,build.VBC,build.TRACK)},
      sources={rel:digest(tree/rel) for rel in receipt['found']},reconstruction='Exact registered F source bytes, newly compiled at declared temporary paths'))
  save(out/'resume/deployment.json',dict(native=str(record_file),pipeline=native['pipeline'],source_files=receipt['required'],
        sources_byte_identical=True,binaries={name:digest(folder/'native'/name) for name in ALL}))
  alias=root/'.runtime_tmp/c626_build'/native['pipeline'];alias.parent.mkdir(parents=True,exist_ok=True)
  if not alias.exists():alias.symlink_to(folder,target_is_directory=True)
 record(root,label='resume_build_after_'+target)
 print(target,compiled['sha256'],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--target',choices=ALL,required=True);a=p.parse_args();prepare(a.workspace,a.target)
