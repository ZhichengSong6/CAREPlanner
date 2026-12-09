"""Exercise file-audit child closure, forbidden reads, and absent traces."""
import time
from round26_common import OUT,save
import no_leak

def run():
    folder=OUT/'checks'/('noleak_'+str(time.time_ns()))
    old=no_leak.OUT;no_leak.OUT=folder
    results=[]
    try:
        for name,forbidden,missing in [('clean',False,False),('world',True,False),('missing',False,True)]:
            d=folder/'windows'/name;t=d/'file_opens';t.mkdir(parents=True)
            save(d/'file_open_actors.json',dict(rows=[dict(node='/local_sparse_scp_planner_node',pid=101)]))
            (t/'trace.101').write_text('12.0 openat(AT_FDCWD, "model.pt", O_RDONLY) = 3\n12.1 clone(child_stack=NULL, flags=CLONE_VM <unfinished ...>\n12.2 <... clone resumed>) = 102\n')
            if not missing:(t/'trace.102').write_text('12.3 openat(AT_FDCWD, "'+('layout.world'if forbidden else 'libtorch.so')+'", O_RDONLY) = 3\n')
            failed=False
            try:no_leak.review(name)
            except RuntimeError:failed=True
            assert failed==(forbidden or missing),name
            results.append(dict(case=name,expected_fail=forbidden or missing,observed_fail=failed))
    finally:no_leak.OUT=old
    save(OUT/'checks/no_leak.json',dict(passed=True,cases=results))
    print('NOLEAK fixtures PASS',flush=True)

if __name__=='__main__':run()
