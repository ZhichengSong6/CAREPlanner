"""Passive producer timestamps, same 120-byte format as command_audit.hpp."""
import os
from pathlib import Path
import struct
import threading
import time

WIRE=struct.Struct('<8Q7d')
_lock=threading.Lock();_fd=None;_seq=0

def begin():
    return time.monotonic_ns() if os.environ.get('CARE_COMMAND_AUDIT_LOG','false')=='true' else 0

def record(began,sim,stage,kind,owner,values):
    if not began:return
    end=time.monotonic_ns()
    global _fd,_seq
    with _lock:
        if _fd is None:
            path=Path(os.environ['CARE_COMMAND_AUDIT_DIR'])/('commands_py_%d.bin'%os.getpid())
            _fd=os.open(str(path),os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_CLOEXEC,0o600)
        _seq+=1
        velocity=list(map(float,values))[:7];velocity += [0.]*(7-len(velocity))
        data=WIRE.pack(_seq,int(began),end,int(sim),int(stage),int(kind),int(owner),os.getpid(),*velocity)
        while data:
            written=os.write(_fd,data)
            if written<=0:raise RuntimeError('Emitter evidence write failed')
            data=data[written:]
