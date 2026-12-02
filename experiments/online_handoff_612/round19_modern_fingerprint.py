"""Prospectively declare installed Python code before any modern task arm."""
import importlib.util,os,re,sys
from functools import lru_cache
from pathlib import Path
import round19_geometry_fingerprint as base
from run_round8_regression import save,load,digest
from round19_protocol import stage
original_wire_inventory=base.wire_inventory

def file_stat(file):
 s=file.stat();return [s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns]

@lru_cache(maxsize=1)
def installed_inventory():
 root=Path(os.environ['CARE_ROUND18_ROOT']);file=stage(root)/'build/prospective_python_installations.json'
 if file.exists():
  data=load(file)
  for p,item in data['files'].items():
   if not Path(p).is_file() or file_stat(Path(p))!=item['stat']:raise RuntimeError('Declared Python installation changed: '+p)
  return {p:v['sha256'] for p,v in data['files'].items()}
 # No new formal window has started when this immutable code inventory is made.
 formal=[r for p in stage(root).glob('*/attempts/*.json') for r in load(p) if r.get('armed') and r.get('registered',{}).get('pipeline')=='LV2' and not r['registered'].get('smoke_sim_s')]
 if formal:raise RuntimeError('Cannot learn an installation inventory after a modern formal exposure')
 folders={Path('/usr/lib/python3.8'),Path('/usr/local/lib/python3.8/dist-packages')}
 for prefix in (Path('/home/zhicheng/miniconda3/envs/ncdf_l4c'),Path('/home/zhicheng/miniconda3/envs/viscdf')):
  folders.update((prefix/'lib').glob('python*'))
 files={}
 for folder in sorted(folders):
  if not folder.is_dir():continue
  for p in folder.rglob('*'):
   if not p.is_file() or not (p.suffix=='.py' or '.so' in p.name):continue
   p=p.resolve()
   if str(p) in files:continue
   files[str(p)]=dict(stat=file_stat(p),sha256=digest(p))
 save(file,dict(files=files,roots=list(map(str,folders)),source='Complete installed source/native module catalogue frozen before any modern formal arm; actual loaded versions must match.',first_task=os.environ['CARE_ROUND18_TAG']))
 return {p:v['sha256'] for p,v in files.items()}

@lru_cache(maxsize=1)
def declared_inventory():
 values=dict(original_wire_inventory())
 if os.environ.get('CARE_PACKAGE_NATIVE_DECLARATION')!='true':return values
 values.update(installed_inventory())
 checkout=Path(__file__).resolve().parents[2]
 for file in (checkout/'experiments/online_handoff_612').rglob('*.py'):
  if file.is_file():values[str(file.resolve())]=base.file_hash(file.resolve())
 return values
base.wire_inventory=declared_inventory

def prearm(root,tag,runtime,modules,smoke=False):
 declared=declared_inventory()
 save(stage(Path(root))/'fingerprints'/tag/'prospective_package_native.json',dict(
  enabled=os.environ.get('CARE_PACKAGE_NATIVE_DECLARATION')=='true',
  files={k:v for k,v in declared.items() if not k.startswith('generated_genpy/')},
  scope='Installed source/native bytes and all local preflight helpers declared BEFORE task arm. No late formal import teaches a new expected version.'))
 return base.prearm(root,tag,runtime,modules,smoke=smoke)
