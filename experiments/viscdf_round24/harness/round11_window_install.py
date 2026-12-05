"""Retained clock/render/CPU installer, then passive stock audit preload."""
import importlib.util
import json
import os
from pathlib import Path
from round22_common import WORKTREE,sha,save

def install(runtime,source_tree,data_dir,renderer='hardware',enable_rgb=False):
    path=WORKTREE/'experiments/viscdf_round22/harness/round11_window_install.py'
    spec=importlib.util.spec_from_file_location('_frozen_window_clock_installer',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    result=module.install(runtime,source_tree,data_dir,renderer,enable_rgb)
    declared=json.loads(Path(os.environ['CARE_ROUND11_TRIAL_FILE']).read_text())['row']
    if declared['stack'] in ('F0L','Fplus'):
        rel=Path('scripts/run_phase_c4_4_verified_regime_smoke.sh');target=Path(runtime)/rel
        source=target.read_text();anchor='roslaunch arm_description gazebo_velocity_control.launch '
        if source.count(anchor)!=1:raise RuntimeError('Unknown final Gazebo launch anchor')
        source=source.replace(anchor,'env LD_PRELOAD="${CARE_STOCK_GATE_LIBRARY}" '+anchor)
        temporary=target.with_suffix('.round24');temporary.write_text(source);temporary.chmod(target.stat().st_mode);os.replace(temporary,target)
        result['manifest']['files'][str(rel)]=sha(target)
        save(Path(data_dir)/'runtime_install.json',result['manifest'])
    return result
