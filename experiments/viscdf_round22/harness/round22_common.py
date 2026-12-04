"""Avoid shadowing the frozen launcher's unrelated module named common."""
import importlib.util
from pathlib import Path
_spec=importlib.util.spec_from_file_location('_round22_protocol_common',Path(__file__).resolve().parents[1]/'common.py')
_module=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_module)
globals().update({k:v for k,v in vars(_module).items() if not k.startswith('_')})
