"""Prospectively declare optional NumPy/SciPy native modules before first arm."""
import importlib.util,os
from functools import lru_cache
from pathlib import Path
import round19_geometry_fingerprint as base
from run_round8_regression import save
from round19_protocol import stage
original_wire_inventory=base.wire_inventory
@lru_cache(maxsize=1)
def declared_inventory():
 values=original_wire_inventory()
 if os.environ.get('CARE_PACKAGE_NATIVE_DECLARATION')!='true':return values
 for name in ('numpy','scipy','trimesh'):
  spec=importlib.util.find_spec(name)
  if spec is None or not spec.submodule_search_locations:continue
  package=Path(next(iter(spec.submodule_search_locations)))
  for folder in (package,package.parent/(name+'.libs')):
   if not folder.exists():continue
   for file in folder.rglob('*.so*'):
    if file.is_file():values[str(file.resolve())]=base.file_hash(file.resolve())
 return values
base.wire_inventory=declared_inventory

def prearm(root,tag,runtime,modules,smoke=False):
 declared=declared_inventory()
 save(stage(Path(root))/'fingerprints'/tag/'prospective_package_native.json',dict(
  enabled=os.environ.get('CARE_PACKAGE_NATIVE_DECLARATION')=='true',
  files={k:v for k,v in declared.items() if not k.startswith('generated_genpy/')},
  scope='Installed package native bytes declared BEFORE task arm, not learned from a late formal import. Actual mapped files still must match the frozen hash inventory.'))
 return base.prearm(root,tag,runtime,modules,smoke=smoke)
