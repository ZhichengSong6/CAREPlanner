"""Exercise pause state preservation on an owned disposable process only."""
import signal,subprocess,sys
import host_control as h
from common31 import *
def run():
    fixture=TMP/'pause_fixtures'/str(time.time_ns());fixture.mkdir(parents=True)
    oldout,oldpause,oldjobs=h.OUT,h.PAUSE,h.registered_jobs
    h.OUT=fixture;h.PAUSE=fixture/'pause.json'
    p=subprocess.Popen([sys.executable,'-c','import time;time.sleep(600)'],start_new_session=True)
    h.registered_jobs=lambda:[h.process(p.pid)]
    def state(wanted):
        limit=time.monotonic()+3
        while time.monotonic()<limit:
            r=h.process(p.pid)
            if(r['state']in('T','t'))==wanted:return
            time.sleep(.01)
        raise RuntimeError('Dummy process state mismatch')
    try:
        with h.paused_GEN('running fixture'):
            state(True)
            with h.paused_GEN('nested same-owner fixture'):state(True)
            state(True)
        state(False);os.killpg(p.pid,signal.SIGSTOP);state(True)
        with h.paused_GEN('preserve earlier pause'):state(True)
        state(True)
        result=dict(qualified=True,wall_ns=time.time_ns(),cwd=os.getcwd(),host_control_sha256=sha(Path(h.__file__)),running_restored=True,pre_stopped_preserved=True,nested_scope_preserved=True,owned_dummy_only=True)
        save(OUT/'AUX/pause_checks'/('check_'+str(result['wall_ns'])+'.json'),result);print('PAUSE_STATE_FIXTURE_PASS',os.getcwd(),flush=True)
    finally:
        os.killpg(p.pid,signal.SIGCONT);os.killpg(p.pid,signal.SIGTERM);p.wait(timeout=5);h.OUT,h.PAUSE,h.registered_jobs=oldout,oldpause,oldjobs
if __name__=='__main__':run()
