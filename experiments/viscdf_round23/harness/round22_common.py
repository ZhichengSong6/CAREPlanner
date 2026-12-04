"""Round23 protocol shim for reused frozen deployment plumbing."""
import importlib.util
from pathlib import Path
_spec=importlib.util.spec_from_file_location('_round23_common_harness',Path(__file__).resolve().parents[1]/'common.py')
_module=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_module)
globals().update({k:v for k,v in vars(_module).items() if not k.startswith('_')})
