"""Keep the rehearsal and legacy recorder within a separate output namespace."""
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType


def activate():
    config=os.environ.get('CARE_ROUND36_LAUNCH_CONFIG')
    if not config:
        return
    settings=json.loads(Path(config).read_text())
    original=Path(settings['code32'])
    spec=importlib.util.spec_from_file_location('paths_config31',original/'paths_config31.py')
    paths=importlib.util.module_from_spec(spec)
    sys.modules['paths_config31']=paths
    spec.loader.exec_module(paths)
    paths.OUT=Path(settings['round_output'])
    paths.TMP=Path(settings['temporary'])
    if paths.OUT.name!='viscdf_round36':
        raise RuntimeError('Wrong output namespace for Round 36')
    os.environ['CARE_ROUND34_NAMESPACE_ACTIVE']='1'
    sys.path[:0]=[str(Path(__file__).parent),str(original/'harness'),str(original),
                  str(paths.WORKTREE/'experiments/viscdf_round22/harness')]
    sys.path.extend(str(p) for p in (paths.LEGACY_CHECKOUT/'scripts',
                                    paths.LEGACY_CHECKOUT/'experiments/online_handoff_612'))

    def registration_file(cohort):
        if cohort not in ('AVG_RH','AVO3S_RH','SMOKE','KMR_RH','KMR','ABL_R1','ABL_R2'):
            raise RuntimeError('Unqualified Round 36 cohort')
        return paths.OUT/'windows'/f'preregistration_{cohort}.json'

    def register(cohort=None):
        return json.loads(registration_file(cohort or os.environ['CARE_ROUND25_COHORT']).read_text())['rows']

    registrar=ModuleType('register_windows')
    registrar.register=register
    registrar.registration_file=registration_file
    sys.modules['register_windows']=registrar
    hm_spec=importlib.util.spec_from_file_location('host_metrics',Path(__file__).parent/'host_metrics.py')
    hm_mod=importlib.util.module_from_spec(hm_spec)
    sys.modules['host_metrics']=hm_mod
    hm_spec.loader.exec_module(hm_mod)
    if os.environ.get('CARE_R34_KM_GRID'):
        from kmr_qualification36 import known_prearm36
        known_prearm36().install(original/'harness/round22_prearm.py')
