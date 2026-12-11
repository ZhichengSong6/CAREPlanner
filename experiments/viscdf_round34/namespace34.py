"""Isolate the old launcher namespace in processes explicitly started for Round34."""
import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType


def activate():
    if not os.environ.get('CARE_ROUND34_LAUNCH_CONFIG'):
        return
    config=Path(os.environ['CARE_ROUND34_LAUNCH_CONFIG'])
    settings=json.loads(config.read_text())
    old=Path(settings['code32'])
    spec=importlib.util.spec_from_file_location('paths_config31',old/'paths_config31.py')
    paths=importlib.util.module_from_spec(spec)
    sys.modules['paths_config31']=paths
    spec.loader.exec_module(paths)
    paths.OUT=Path(settings['round_output'])
    paths.TMP=Path(settings['temporary'])
    os.environ['CARE_ROUND34_NAMESPACE_ACTIVE']='1'

    def register(cohort=None):
        selected=cohort or os.environ['CARE_ROUND25_COHORT']
        if selected not in ('SMOKE','CLEAN','ETP_RH','ETP_DEV','LADDER','KM_RH','KM_DEV'):
            raise RuntimeError('Unknown Round34 development cohort')
        return json.loads((paths.OUT/'windows'/f'preregistration_{selected}.json').read_text())['rows']

    registrar=ModuleType('register_windows')
    registrar.register=register
    registrar.registration_file=lambda selected:paths.OUT/'windows'/f'preregistration_{selected}.json'
    sys.modules['register_windows']=registrar
    temp=str(Path(__file__).resolve().parent)
    sys.path[:0]=[temp,str(old/'harness'),str(old),str(paths.WORKTREE/'experiments/viscdf_round22/harness')]
    sys.path.extend(str(path) for path in (
        paths.LEGACY_CHECKOUT/'scripts',
        paths.LEGACY_CHECKOUT/'experiments/online_handoff_612',
    ))
    if os.environ.get('CARE_R34_KM_GRID'):
        from km_prearm import install
        install(old/'harness/round22_prearm.py')
