"""Bind inherited helpers to Round35 output and the declared development cohorts."""
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType


def activate():
    config=os.environ.get('CARE_ROUND34_LAUNCH_CONFIG')
    if not config:
        return
    settings=json.loads(Path(config).read_text())
    old=Path(settings['code32'])
    spec=importlib.util.spec_from_file_location('paths_config31',old/'paths_config31.py')
    paths=importlib.util.module_from_spec(spec)
    sys.modules['paths_config31']=paths
    spec.loader.exec_module(paths)
    paths.OUT=Path(settings['round_output'])
    paths.TMP=Path(settings['temporary'])
    if paths.OUT.name!='viscdf_round35':
        raise RuntimeError('Wrong Round35 output namespace')
    os.environ['CARE_ROUND34_NAMESPACE_ACTIVE']='1'
    sys.path[:0]=[str(Path(__file__).parent),str(old/'harness'),str(old),
                  str(paths.WORKTREE/'experiments/viscdf_round22/harness')]
    sys.path.extend(str(p) for p in (paths.LEGACY_CHECKOUT/'scripts',
                                    paths.LEGACY_CHECKOUT/'experiments/online_handoff_612'))

    def registration_file(cohort):
        if cohort not in ('SMOKE','KM_RH','KM_DEV','AVR_RH','AVR_DEV'):
            raise RuntimeError('Unregistered Round35 development cohort')
        return paths.OUT/'windows'/f'preregistration_{cohort}.json'

    def register(cohort=None):
        return json.loads(registration_file(cohort or os.environ['CARE_ROUND25_COHORT']).read_text())['rows']

    registrar=ModuleType('register_windows')
    registrar.register=register
    registrar.registration_file=registration_file
    sys.modules['register_windows']=registrar
    if os.environ.get('CARE_R34_KM_GRID'):
        from reuse35 import known_prearm
        known_prearm().install(old/'harness/round22_prearm.py')
