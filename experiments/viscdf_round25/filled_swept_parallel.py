"""Trial-independent scheduling only; same checked rigid-frame computation."""
import multiprocessing,types
from round25_common import *
import filled_swept_frame as frame

class TrialPool:
    def __init__(self,workers):self.pool=multiprocessing.get_context('fork').Pool(workers)
    def __enter__(self):self.pool.__enter__();return self
    def __exit__(self,*args):return self.pool.__exit__(*args)
    def map(self,function,groups):
        chunks=[group[i:i+20]for group in groups for i in range(0,len(group),20)]
        original=[row['id']for group in groups for row in group];partitioned=[row['id']for chunk in chunks for row in chunk]
        if original!=partitioned or len(set(original))!=2424:raise RuntimeError('Trial partition changed the fixed development dataset')
        save(frame.f.FILLED/'parallel_partition.json',dict(trials=2424,workers=8,chunk_size=20,chunks=len(chunks),
            source_sha256=sha(__file__),same_original_trial_order=True,each_trial_exactly_once=True,new_physical_trials=0,
            proof='Every trial reconstruction depends only on its immutable source/state/history and fixed parameters. Contiguous within-session chunks preserve all trial IDs once; the canonical aggregator restores registered ID order before statistics and fitting.'))
        return self.pool.map(function,chunks,chunksize=1)

def run():
    available=int(next(l.split()[1]for l in Path('/proc/meminfo').read_text().splitlines()if l.startswith('MemAvailable:')))*1024
    if len(os.sched_getaffinity(0))<20 or available<18_000_000_000:raise RuntimeError('Eight offline workers require20 available CPUs and18GB available RAM; use the checked sequential-session runner otherwise')
    frame.f.multiprocessing=types.SimpleNamespace(get_context=lambda method:types.SimpleNamespace(Pool=lambda ignored:TrialPool(8)))
    original_save=frame.f.original.save
    def marked(path,value):
        if isinstance(value,dict)and 'trial_max_error_m'in value:value=dict(value,trial_scheduler_sha256=sha(__file__))
        return original_save(path,value)
    frame.f.original.save=marked;frame.run()

if __name__=='__main__':
    with allocation('Round25 eight-worker trial-independent filled-sweep diagnostics'):run()
