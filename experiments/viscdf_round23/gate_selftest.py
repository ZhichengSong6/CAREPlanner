"""Gate fault injection without starting ROS, Gazebo, or touching live latches."""
import copy
import time
from common import OUT, TMP, save
import start_gate

def run():
    fixture=TMP/('gate_selftest_tb1_'+str(time.time_ns()));fixture.mkdir(exist_ok=False)
    previous=start_gate.OUT;start_gate.OUT=fixture
    base=dict(wall_ns=0,project_upper_bytes=69_000_000_000,pause_starts=False)
    cases=[]
    try:
        for key in ['CB','DA','TB1','S1','S2','S3','S4']:save(fixture/'qualification'/f'{key}.json',dict(qualified=True))
        def check(name,kind,changes=None,want=True,first=True):
            row=dict(base,wall_ns=time.time_ns());row.update(changes or {})
            save(fixture/'disk/live.json',row);answer=start_gate.check(kind,first)
            if answer['allowed']!=want:raise RuntimeError(name+': '+str(answer))
            cases.append(dict(name=name,expected_allowed=want,actual_allowed=answer['allowed'],reasons=answer['reasons']))
        check('fresh first F0L','F0L')
        check('first task exactly70GB','F0L',dict(project_upper_bytes=70_000_000_000))
        check('first task above70GB','F0L',dict(project_upper_bytes=70_000_000_001),False)
        check('first calibration above76GB','calibration',dict(project_upper_bytes=76_000_000_001),False)
        check('heartbeat older than4s','F0L',dict(wall_ns=time.time_ns()-4_000_000_001),False)
        check('future-dated heartbeat','F0L',dict(wall_ns=time.time_ns()+1_000_000_000),False)
        check('monitor recovery pause','F0L',dict(pause_starts=True),False)
        save(fixture/'qualification/DA.json',dict(qualified=False))
        check('unqualified audit closes F0L','F0L',want=False)
        check('F0 fallback independent of DA','F0')
        save(fixture/'qualification/DA.json',dict(qualified=True))
        save(fixture/'qualification/TB1.json',dict(qualified=False))
        check('unqualified TB1 closes Fplus','F+',want=False)
        check('F0L independent of TB1','F0L')
        save(fixture/'online_stop.json',dict(test_fixture_only=True))
        check('retained stop blocks F0L','F0L',want=False)
        # The fixture is intentionally retained; no reset API is exercised.
        save(OUT/'checks/start_gate_tb1.json',dict(passed=True,cases=cases,live_stop_files_touched=False,experiments_started=0))
    finally:start_gate.OUT=previous
    print('start gate fault cases',len(cases),'passed')

if __name__=='__main__':run()
