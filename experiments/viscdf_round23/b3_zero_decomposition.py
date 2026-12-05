"""Invalid B3 diagnostic only, evaluated by B3's own C++ upper bound."""
import ctypes as ct
import json
import subprocess
import numpy as np
from round23_common import OLD,OUT,TMP,WORKTREE,save,sha

def run():
    table=json.loads((OLD/'B3/brake_table_B3.json').read_text())
    source=WORKTREE/'experiments/viscdf_round22/b3_bound_api.cpp'
    binary=TMP/'b3_diagnostic_bound.so'
    subprocess.run(['c++','-std=c++14','-O2','-shared','-fPIC',str(source),
        '-I'+str(WORKTREE/'src/care_confidence_map/include'),'-o',str(binary)],check=True)
    lib=ct.CDLL(str(binary));array=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    lib.b3_box.argtypes=[array,ct.c_double,array,array,ct.c_double,array]
    lib.b3_error.restype=ct.c_char_p
    rows=[]
    acceleration=np.ascontiguousarray(table['acceleration_rad_s2'],float)
    vmax=np.ascontiguousarray(table['velocity_limits_rad_s'],float)
    tau=table['guard']['latency_s']
    for link,row in table['links'].items():
        lever=np.ascontiguousarray(row['lever_m'],float);output=np.empty(10)
        if lib.b3_box(lever,0.,acceleration,vmax,tau,output):raise RuntimeError(lib.b3_error().decode())
        h=table['hard_floor_m'];e=row['e_m'][0];k=table['k'];s=k*output[2]
        expected=row['s_m'][0]
        if not np.isclose(s,expected,rtol=0,atol=1e-10):raise RuntimeError('B3 own-function reproduction differs')
        rows.append(dict(link=link,h_mm=1000*h,e_mm=1000*e,
            delay_worst_acceleration_mm=1000*k*output[0],
            subsequent_braking_from_delay_acceleration_mm=1000*k*output[1],s0_mm=1000*s,
            r0_mm=1000*(h+e+s),original_F0_VBC_mm=20.))
    save(OUT/'TB1/B3_zero_decomposition.json',dict(rows=rows,B3_table_sha256=sha(OLD/'B3/brake_table_B3.json'),
        bound_header_sha256=sha(WORKTREE/'src/care_confidence_map/include/care_confidence_map/brake_bound_b3.hpp'),
        diagnostic_only=True,B3_invalid=True,not_used_by_TB1=True,
        bound_age_argument_s=tau,coefficient_k=table['k']))
    print(json.dumps(rows,indent=2))

if __name__=='__main__':run()
