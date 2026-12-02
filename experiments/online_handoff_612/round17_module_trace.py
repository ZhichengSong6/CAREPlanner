"""Installed as sitecustomize: observe loaded files without touching ROS control."""
import atexit
import hashlib
import json
import os
import sys
import threading
import time


def _start():
    folder=os.environ.get('CARE_LOADED_MODULE_DIRECTORY')
    if os.getenv('CARE_LOADED_CODE_TRACE')!='true' or not folder:
        return
    os.makedirs(folder,exist_ok=True)
    cache={};observed={};lock=threading.Lock();stop=threading.Event()
    def snapshot():
        with lock:snapshot_locked()
    def snapshot_locked():
        try:
            entries={}
            for name,module in tuple(sys.modules.items()):
                path=getattr(module,'__file__',None)
                if not path or not os.path.isfile(path):continue
                path=os.path.realpath(path);stat=os.stat(path);key=(path,stat.st_size,stat.st_mtime_ns)
                if key not in cache:
                    with open(path,'rb') as f:cache[key]=hashlib.sha256(f.read()).hexdigest()
                entries[name]=dict(path=path,sha256=cache[key],bytes=stat.st_size)
            for name,entry in entries.items():
                key=name if name not in observed or observed[name]==entry else name+'#'+entry['sha256']
                observed[key]=entry
            value=dict(pid=os.getpid(),argv=sys.argv,wall_ns=time.time_ns(),modules=observed)
            path=os.path.join(folder,str(os.getpid())+'.json');tmp=path+'.tmp-'+str(threading.get_ident())
            with open(tmp,'w') as f:json.dump(value,f,separators=(',',':'))
            os.replace(tmp,path)
        except Exception:
            # Observation failure is a failed fingerprint audit, never a
            # reason to interrupt a robot callback or modify an issued command.
            pass
    def loop():
        while not stop.is_set():
            snapshot();stop.wait(2.)
    def final_snapshot():
        stop.set();snapshot()
    atexit.register(final_snapshot)
    threading.Thread(target=loop,name='loaded-code-observer',daemon=True).start()


_start()
