"""Cross-language IPC/core stress, explicitly NOT full ROS S3 acceptance."""
import ctypes as ct
from pathlib import Path
import struct
import subprocess
import sys
import time
import numpy as np
from common import WORKTREE, OUT, sha, save
sys.path.insert(0,str(WORKTREE/'src/egocentric_arm_planner/scripts'))
from shared_stop_latch import SharedStopLatch, create, WORDS, EVENT, NOMINAL


def run():
    source=Path(__file__).with_suffix('.cpp');include=WORKTREE/'src/care_velocity_controller/include'
    signature=sha(source)+sha(include/'care_velocity_controller/shared_stop_latch.hpp')+sha(include/'care_velocity_controller/expiring_velocity_core.hpp')
    file=Path('/tmp')/('care_s3_unit_'+signature[:16]+signature[-16:]+'.so')
    if not file.exists():subprocess.run(['c++','-std=c++14','-O2','-shared','-fPIC','-pthread','-I'+str(include),str(source),'-o',str(file)],check=True)
    lib=ct.CDLL(str(file));callback=ct.CFUNCTYPE(None,ct.c_uint64)
    lib.run_s3_unit_trial.argtypes=[ct.c_char_p,callback,ct.c_int64,ct.c_int,ct.c_int];lib.run_s3_unit_trial.restype=ct.c_int
    folder=OUT/'S3/component_stress';folder.mkdir(parents=True,exist_ok=True);rows=[]
    for index in range(1000):
        path=folder/('%04d.latch'%index)
        if path.exists():raise RuntimeError('Do not reset or overwrite a retained unit latch')
        create(path);latch=SharedStopLatch(path,force=True);smoothing=index%3==0;queued=index%3==1
        offset=(-100_000 if index%2 else 100_000) if index<400 else int((index%11-5)*83_000)
        clock={}
        @callback
        def trip(began):
            with latch.guard() as g:
                clock['began']=began
                g.trip_if_below(-.001,.005,100_000_000_000+time.monotonic_ns()-began,index+1)
                clock['decision']=g.words[4]
        errors=lib.run_s3_unit_trial(str(path).encode(),trip,offset,smoothing,queued)
        with latch.guard() as g:words=g.words.copy()
        latch.close()
        data=path.with_name(path.name+'.events.bin').read_bytes()
        if len(data)%EVENT.size:raise RuntimeError('Partial stop trace')
        events=[EVENT.unpack_from(data,i) for i in range(0,len(data),EVENT.size)]
        nominal_after=[e for e in events if e[4]==NOMINAL and e[1]>=words[4]]
        boundary=(clock['decision']-clock['began'])%10_000_000
        boundary=min(boundary,10_000_000-boundary)
        if errors or words[24] or nominal_after:raise RuntimeError('Shared stop linearization failed')
        rows.append(dict(index=index,smoothing=smoothing,queued=queued,boundary_within_05ms=boundary<=500_000,
            decision_to_latch_us=(words[5]-words[4])/1000.,
            latch_to_first_brake_us={str(s):(words[8+s]-words[5])/1000. for s in (1,2,4)},
            original_outputs_after_decision=0,events=len(events)))
        if index%100==0:print('S3 component stress',index+1,'/1000',flush=True)
    def summary(values):return dict(p50_us=float(np.percentile(values,50)),p99_us=float(np.percentile(values,99)),max_us=max(values))
    save(OUT/'S3/component_stress.json',dict(passed=True,injections=len(rows),
        boundary_injections=sum(r['boundary_within_05ms'] for r in rows),
        smoothing_injections=sum(r['smoothing'] for r in rows),queued_injections=sum(r['queued'] for r in rows),
        decision_to_latch=summary([r['decision_to_latch_us'] for r in rows]),
        latch_to_first_brake={str(s):summary([r['latch_to_first_brake_us'][str(s)] for r in rows]) for s in (1,2,4)},
        original_after_decision=0,scope='Actual shared C++/Python POSIX gate and native actuator core. Does not replace the required full ROS output-chain injection.',
        qualifies_S3=False,source_signature=signature,rows=rows))


if __name__=='__main__':run()
