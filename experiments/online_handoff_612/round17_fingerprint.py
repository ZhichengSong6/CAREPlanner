"""Attest loaded native/Python bytes against a frozen per-role code inventory."""
import argparse
import hashlib
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import xmlrpc.client
from round17_protocol import stage, sha
from run_round8_regression import load, save


def logical(path, runtime):
    path=Path(path).resolve();runtime=Path(runtime).resolve()
    try:return 'runtime/'+str(path.relative_to(runtime))
    except ValueError:pass
    # All checked-out analysis helpers use a common, frozen path in every window.
    return str(path)


@lru_cache(maxsize=8192)
def hash_version(path,size,mtime_ns,ctime_ns,inode):
    return sha(Path(path))


def file_hash(path):
    stat=Path(path).stat()
    return hash_version(str(path),stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns,stat.st_ino)


def native_maps(pids, runtime):
    result={};errors=[];generated=[]
    for pid in pids:
        try:
            executable=Path('/proc/%d/exe'%pid).resolve(strict=True)
            paths={executable}
            for row in Path('/proc/%d/maps'%pid).read_text().splitlines():
                parts=row.split(maxsplit=5)
                if len(parts)==6 and parts[5].startswith('/') and 'x' in parts[1]:
                    if parts[5].startswith('/memfd:/.gl') and parts[5].endswith(' (deleted)'):
                        generated.append(dict(pid=pid,address_range=parts[0],name=parts[5],
                            kind='NVIDIA runtime-generated memory shader; not an on-disk binary or shared library'))
                    else:paths.add(Path(parts[5]))
            for path in paths:
                if not path.is_file():
                    errors.append(dict(pid=pid,path=str(path),reason='mapped_executable_unreadable'));continue
                key=logical(path,runtime);digest=file_hash(path)
                if key in result and result[key]!=digest:raise ValueError('Conflicting mapped code identity')
                result[key]=digest
        except (FileNotFoundError,ProcessLookupError):
            continue
        except PermissionError as e:errors.append(dict(pid=pid,reason=str(e)))
    return result,errors,generated


def python_maps(directory, runtime):
    result={};pids=[]
    for file in Path(directory).glob('*.json'):
        data=load(file);pids.append(data['pid'])
        for module in data['modules'].values():
            key=logical(module['path'],runtime);digest=module['sha256']
            if key in result and result[key]!=digest:raise ValueError('Conflicting Python module bytes: '+key)
            result[key]=digest
    return result,pids


def ros_pids():
    import rosgraph
    master=rosgraph.Master('/round17_loaded_code_observer')
    pub,sub,services=master.getSystemState()
    names={node for rows in (pub,sub,services) for _,nodes in rows for node in nodes}
    result={}
    for name in names:
        try:
            uri=master.lookupNode(name)
            code,_,pid=xmlrpc.client.ServerProxy(uri).getPid('/round17_loaded_code_observer')
            if code==1:result[name]=pid
        except Exception:continue
    return result


def compare_frozen(frozen, actual):
    return [dict(file=k,expected=frozen.get(k),actual=v,
                 reason='unregistered_loaded_file' if k not in frozen else 'changed_loaded_bytes')
            for k,v in actual.items() if frozen.get(k)!=v]


def collect(root, tag, runtime, modules, *, freeze=False):
    out=stage(root);dest=out/'fingerprints'/tag;dest.mkdir(parents=True,exist_ok=True)
    python,pypids=python_maps(modules,runtime)
    nodes=ros_pids()
    native,errors,generated=native_maps(set(nodes.values())|set(pypids),runtime)
    previous={};native_keys=set()
    for file in (dest/'prearm.json',dest/'snapshot.json'):
        if file.exists():
            old=load(file);previous.update(old['actual_files']);native_keys.update(old.get('native_file_keys',()))
    native_keys.update(native)
    for key,value in {**native,**python}.items():
        if key in previous and previous[key]!=value:errors.append(dict(file=key,reason='loaded_code_changed_during_window'))
    actual={**previous,**native,**python}
    # The version fingerprint includes the complete deployed Python inventory,
    # so a harmless lazy-import subset change cannot hide a version difference.
    # Actual loaded subsets remain separate and are checked file by file.
    inventory=dict(actual)
    for base in ('scripts','src','outputs/cdf_model_ab'):
        for file in (Path(runtime)/base).rglob('*.py'):
            if file.is_file():inventory[logical(file,runtime)]=file_hash(file)
    baseline=out/'build/loaded_code_freeze.json'
    if freeze and not baseline.exists():
        for file in (out/'fingerprints').glob('*smoke*/snapshot.json'):
            for key,value in load(file)['actual_files'].items():
                if key in inventory and inventory[key]!=value:
                    raise ValueError('Smoke and formal code differ: '+key)
                inventory[key]=value
        save(baseline,dict(files=inventory,
             fingerprint=hashlib.sha256(json.dumps(inventory,sort_keys=True,separators=(',',':')).encode()).hexdigest(),
             first_window=tag,scope='Loaded native bytes plus complete deployed Python inventory; actual subsets checked separately'))
    frozen=load(baseline) if baseline.exists() else None
    missing=[] if frozen is None else compare_frozen(frozen['files'],actual)
    value=dict(tag=tag,nodes=nodes,native_files=len(native_keys),native_file_keys=sorted(native_keys),python_files=len(python),
         python_processes=pypids,actual_files=actual,errors=errors,differences=missing,generated_executable_regions=generated,
         fingerprint=None if frozen is None else frozen['fingerprint'],
         qualified=bool(frozen and python and native_keys and not errors and not missing),
         wall_ns=time.time_ns(),scope='Every observed loaded file must match frozen bytes; unknown files veto cohort inclusion')
    save(dest/('prearm.json' if freeze else 'snapshot.json'),value)
    return value


def prearm(root, tag, runtime, modules, smoke=False):
    time.sleep(2.1)  # Before task arm; let the passive module observer flush.
    result=collect(Path(root),tag,Path(runtime),Path(modules),freeze=not smoke)
    if not result['python_files'] or not result['native_files'] or result['errors']:
        raise RuntimeError('Incomplete actual loaded-code evidence before arm')
    if not smoke and not result['qualified']:
        raise RuntimeError('Loaded build fingerprint mismatch; window excluded')
    folder=stage(Path(root))/'fingerprints'/tag
    with (folder/'observer.log').open('w') as log:
        child=subprocess.Popen([sys.executable,'-B',str(Path(__file__).resolve()),str(root),tag,str(runtime),str(modules),
             '--watch-parent',str(os.getpid())],stdout=log,stderr=subprocess.STDOUT)
    save(folder/'observer_process.json',dict(pid=child.pid,parent_pid=os.getpid(),passive_only=True))
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('workspace',type=Path);p.add_argument('tag');p.add_argument('runtime',type=Path);p.add_argument('modules',type=Path)
    p.add_argument('--freeze',action='store_true');p.add_argument('--watch-parent',type=int);a=p.parse_args()
    if not a.watch_parent:
        print(collect(a.workspace,a.tag,a.runtime,a.modules,freeze=a.freeze))
    else:
        while True:
            try:os.kill(a.watch_parent,0)
            except ProcessLookupError:break
            try:
                r=collect(a.workspace,a.tag,a.runtime,a.modules)
                print(a.tag,len(r['actual_files']),r['qualified'],flush=True)
            except Exception as error:print('observer_error',repr(error),flush=True)
            time.sleep(2.)
