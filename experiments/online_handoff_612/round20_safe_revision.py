"""Preserve the excluded replay build and fork a timer-safe source cohort."""
import argparse,copy,shutil
from pathlib import Path
from round20_protocol import W,stage
from round11_sources import copy_tree
from round20_build import atomic_copy
from run_round8_regression import load,save,digest,immutable

def run(root):
 out=stage(root);old=root/'.runtime_tmp/c630_build/LV3';new=root/'.runtime_tmp/c630_build/LV3_safe';new.mkdir(parents=True,exist_ok=True)
 rel='src/egocentric_arm_planner/scripts/c4_4_verified_regime_manager_node.py'
 if not (new/'tree').exists():copy_tree(old/'tree',new/'tree')
 atomic_copy(W/rel,new/'tree'/rel)
 if not (new/'native').exists():(new/'native').symlink_to(old/'native',target_is_directory=True)
 if not (new/'safety').exists():shutil.copytree(old/'safety',new/'safety',symlinks=True)
 native=copy.deepcopy(load(out/'c/native.json'));native.update(source_tree=str(new/'tree'),tracking_base_tree=str(new/'tree'))
 native['changed_sources'][rel]=digest(new/'tree'/rel)
 if not (new/'tree/round3_sources.json').exists():atomic_copy(old/'tree/round3_sources.json',new/'tree/round3_sources.json')
 manifest=load(new/'tree/round3_sources.json');manifest['files'][rel]=digest(new/'tree'/rel);save(new/'tree/round3_sources.json',manifest)
 safety=load(new/'safety/build.json');safety['sources'][rel]=digest(new/'tree'/rel);save(new/'safety/build.json',safety)
 save(out/'c/native_safe.json',native)
 immutable(out/'build/timer_safe_revision.json',dict(reason='Fixed replay suppresses planning/mode changes only; original execution freshness and VBC safety-hold publication restored',
  previous_python_sha256=digest(old/'tree'/rel),current_python_sha256=digest(new/'tree'/rel),native_binaries_byte_identical=True,old_build_unchanged=True,
  excluded_formal='c630xr014e1',count_excluded_in13_start_limit=True))
 save(out/'exclusions/c630xr014e1.json',dict(reason='Replay prototype returned before regime safety timer publication; not equivalent to unchanged execution safety chain',qualified_for_group=False,counts_as_formal_start=True,raw_must_be_retained=True))
 print('Timer-safe isolated source registered; all native bytes unchanged',flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
