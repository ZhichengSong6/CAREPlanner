"""One host allocation for Gazebo, large A1 batches, labels and training."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import time
from round23_common import OUT, TMP, save

@contextmanager
def allocation(role,parallel_offline=False):
    TMP.mkdir(parents=True,exist_ok=True)
    lock=(TMP/'host_allocation.lock').open('a')
    if parallel_offline and role=='Gazebo':raise ValueError('Gazebo always requires the exclusive allocation')
    fcntl.flock(lock,(fcntl.LOCK_SH if parallel_offline else fcntl.LOCK_EX)|fcntl.LOCK_NB)
    # Also refuse pre-existing Gazebo outside the round23 lock protocol.
    forbidden=('gzserver','gzclient','rosmaster','roscore') if role=='Gazebo' else ('gzserver','gzclient')
    for proc in Path('/proc').glob('[0-9]*/comm'):
        try:name=proc.read_text().strip()
        except (OSError,PermissionError):continue
        if name in forbidden:raise RuntimeError(name+' running; host is not exclusive')
    # Independent offline work may share the host. Its shared lock still
    # prevents ANY protocol Gazebo launch until all such work has finished.
    # Use separate evidence files to avoid concurrent atomic-rename races.
    state=(OUT/'host_allocations'/(str(os.getpid())+'_'+str(time.time_ns())+'.json')) if parallel_offline else OUT/'host_allocation.json'
    save(state,dict(role=role,pid=os.getpid(),wall_ns=time.time_ns(),active=True,parallel_offline=parallel_offline))
    try:yield
    finally:
        save(state,dict(role=role,pid=os.getpid(),wall_ns=time.time_ns(),active=False,parallel_offline=parallel_offline))
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()
