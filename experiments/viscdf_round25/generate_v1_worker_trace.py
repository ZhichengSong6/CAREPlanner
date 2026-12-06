"""Same registered construction, with passive worker stack-dump support."""
import faulthandler,signal
from round25_common import *
import generate_v1_proof_skip

if __name__=='__main__':
    faulthandler.register(signal.SIGUSR1,all_threads=True,chain=False)
    save(OUT/'GEN/worker_trace_registration.json',dict(pid=os.getpid(),source_sha256=sha(__file__),
        proposal_source_sha256=sha(generate_v1_proof_skip.__file__),signal='SIGUSR1',
        passive_only=True,role='Only offline GEN workers; no ROS actors or task commands'))
    generate_v1_proof_skip.run()
