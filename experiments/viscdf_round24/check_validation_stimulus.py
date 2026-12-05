"""The unchanged production motion guard, before any physical exposure."""
import ctypes as ct
import json
import shlex
import subprocess
import numpy as np
from round24_common import WORKTREE,OUT,TMP,sha,save

def check(cohort):
    source=WORKTREE/'experiments/viscdf_round22/check_stimulus.cpp'
    header=WORKTREE/'src/egocentric_arm_planner/include/egocentric_arm_planner/execution_motion_contract.hpp'
    binary=TMP/('tb1_reference_guard_'+sha(header)[:12]+'.so')
    if not binary.exists():
        flags=shlex.split(subprocess.check_output(['pkg-config','--cflags','--libs','roscpp'],text=True))
        subprocess.run(['c++','-std=c++14','-O2','-shared','-fPIC',
            '-I'+str(WORKTREE/'src/care_confidence_map/include'),'-I'+str(WORKTREE/'src/egocentric_arm_planner/include'),
            '-I/usr/include/eigen3',str(source),'-o',str(binary),*flags],check=True)
    lib=ct.CDLL(str(binary));a=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int64,flags='C_CONTIGUOUS')
    lib.check_stimulus.argtypes=[i,a,a,ct.c_int];lib.check_stimulus.restype=ct.c_int
    rows=[]
    for row in json.loads((OUT/'TB2'/cohort/'design.json').read_text())['rows']:
        knots=row['knots'];times=np.asarray([k['t_ns'] for k in knots],np.int64)
        q=np.ascontiguousarray([k['q'] for k in knots],float);v=np.ascontiguousarray([k['v'] for k in knots],float)
        rows.append(dict(index=row['index'],guard_code=int(lib.check_stimulus(times,q,v,len(times)))))
    result=dict(passed=all(r['guard_code']==0 for r in rows),rows=rows,production_guard_sha256=sha(header),
        design_sha256=sha(OUT/'TB2'/cohort/'design.json'),integer_ROS_duration=True)
    save(OUT/'TB2'/cohort/'reference_guard.json',result)
    print(cohort,'reference guard',len(rows),'passed',result['passed'],'failures',[r for r in rows if r['guard_code']])
    if not result['passed']:raise RuntimeError('Physical collection forbidden: reference guard failed')
    return result

if __name__=='__main__':
    import sys
    check(sys.argv[1])
