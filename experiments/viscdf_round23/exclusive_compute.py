"""One host allocation for Gazebo, large A1 batches, labels and training."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import time
from round23_common import OUT, TMP, save

@contextmanager
def allocation(role):
    TMP.mkdir(parents=True,exist_ok=True)
    lock=(TMP/'host_allocation.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    # Also refuse pre-existing Gazebo outside the round23 lock protocol.
    forbidden=('gzserver','gzclient','rosmaster','roscore') if role=='Gazebo' else ('gzserver','gzclient')
    for proc in Path('/proc').glob('[0-9]*/comm'):
        try:name=proc.read_text().strip()
        except (OSError,PermissionError):continue
        if name in forbidden:raise RuntimeError(name+' running; host is not exclusive')
    save(OUT/'host_allocation.json',dict(role=role,pid=os.getpid(),wall_ns=time.time_ns(),active=True))
    try:yield
    finally:
        save(OUT/'host_allocation.json',dict(role=role,pid=os.getpid(),wall_ns=time.time_ns(),active=False))
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
