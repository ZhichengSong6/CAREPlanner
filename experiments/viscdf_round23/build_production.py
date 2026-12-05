"""Reuse pinned compiler recipes, isolated round23 output, stock never rebuilt."""
import argparse
import importlib.util
from round23_common import WORKTREE,TMP,OUT

def run(targets):
    spec=importlib.util.spec_from_file_location('_round23_pinned_recipes',WORKTREE/'experiments/viscdf_round22/build_native.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    module.FOLDER=TMP/'production_build';module.OUT=OUT
    allowed={'trajectory_execution_manager_node','trajectory_vbc_selector_temporal_cluster_node'}
    for target in targets:
        if target not in allowed:raise RuntimeError('Not an authorized production target')
        module.build(target)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('targets',nargs='+');run(p.parse_args().targets)
