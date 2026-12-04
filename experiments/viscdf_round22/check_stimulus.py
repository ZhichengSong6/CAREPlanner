"""Use the actual unchanged F0 motion guard before physical bench exposure."""
import ctypes as ct
from pathlib import Path
import shlex
import subprocess
import numpy as np
from common import WORKTREE, OUT, sha, save
from b3_design import enroll
from brake_start_trials import profile
import rospy


def check(cohort='fit'):
    source=Path(__file__).with_suffix('.cpp');header=WORKTREE/'src/egocentric_arm_planner/include/egocentric_arm_planner/execution_motion_contract.hpp'
    file=Path('/tmp')/('care_stimulus_'+sha(source)[:12]+sha(header)[:12]+'.so')
    if not file.exists():
        flags=shlex.split(subprocess.check_output(['pkg-config','--cflags','--libs','roscpp'],text=True))
        subprocess.run(['c++','-std=c++14','-O2','-shared','-fPIC',
            '-I'+str(WORKTREE/'src/care_confidence_map/include'),'-I'+str(WORKTREE/'src/egocentric_arm_planner/include'),
            '-I/usr/include/eigen3',str(source),'-o',str(file)]+flags,check=True)
    lib=ct.CDLL(str(file));a=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int64,flags='C_CONTIGUOUS')
    lib.check_stimulus.argtypes=[i,a,a,ct.c_int];lib.check_stimulus.restype=ct.c_int
    d=enroll(cohort);rows=[]
    for r in d['rows']:
        knots=profile(r,np.asarray(r['q_initial']));t=np.array([rospy.Duration.from_sec(k[0]).to_nsec() for k in knots],np.int64)
        q=np.ascontiguousarray([k[1] for k in knots]);v=np.ascontiguousarray([k[2] for k in knots])
        result=int(lib.check_stimulus(t,q,v,len(t)));rows.append(dict(index=r['index'],guard_code=result))
    result=dict(passed=all(r['guard_code']==0 for r in rows),rows=rows,source_sha256=sha(source),
                unchanged_F0_guard_sha256=sha(header),ROS_duration_quantization=True)
    save(OUT/'B3'/cohort/'reference_guard_selfcheck.json',result);print(cohort,len(rows),'references; failed',[r for r in rows if r['guard_code']],flush=True)
    return result


if __name__=='__main__':
    import sys
    check(sys.argv[1] if len(sys.argv)>1 else 'fit')
