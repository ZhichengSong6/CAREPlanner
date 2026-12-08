"""One bounded clock-race recheck; no threshold or frame coverage change."""
import ast
from round26_common import *

def run():
    import numpy as np
    source=Path(__file__).with_name('window_supervisor.py');tree=ast.parse(source.read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='clock_race_retry')
    scope=dict(WIRE=np.dtype([('record','V236')]))
    exec(compile(ast.Module(body=[fn],type_ignores=[]),str(source),'exec'),scope)
    check=scope['clock_race_retry']
    assert check(23_018_000_000,23_279_000_000,23_018_000_000,236*300,False)
    assert not check(23_018_000_000,23_279_000_000,23_018_000_000,236*300,True)
    assert not check(23_018_000_000,23_279_000_000,23_018_000_000,0,False)
    assert not check(23_018_000_000,23_019_000_000,22_000_000_000,236*300,False)
    assert not check(23_018_000_000,23_279_000_000,23_270_000_000,236*300,False)
    assert source.read_text().count("stop('external_physics_backlog_over200ms'")==1
    save(OUT/'checks/supervisor_clock.json',dict(passed=True,source_sha256=sha(source),
        root='New clock callback after old-clock filtering can leave available frames unread before the lag decision',
        exactly_one_immediate_resample=True,unchanged_backlog_threshold_ns=200_000_000,
        no_clock_race_no_retry=True,no_unread_frames_no_retry=True))
    print('Clock race fixture PASS: one immediate causal drain; same200ms limit',flush=True)

if __name__=='__main__':run()
