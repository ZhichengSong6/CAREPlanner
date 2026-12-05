"""ABI wrapper of the single C++ TB1 candidate, never a separate predictor."""
import ctypes as ct
import subprocess
from pathlib import Path
import numpy as np
from round23_common import OUT,TMP,WORKTREE,sha,save

def build():
    folder=WORKTREE/'experiments/viscdf_round23';binary=TMP/'libtb1_motion.so'
    subprocess.run(['c++','-std=c++14','-O3','-shared','-fPIC',str(folder/'tb1_motion_api.cpp'),'-o',str(binary)+'.new'],check=True)
    __import__('os').replace(str(binary)+'.new',binary)
    header=WORKTREE/'src/care_confidence_map/include/care_confidence_map/tb1_motion.hpp'
    save(OUT/'TB1/core_build.json',dict(binary=str(binary),sha256=sha(binary),
        shared_implementation=str(header),header_sha256=sha(header),
        qualified=False,latency_measured=False,error_envelope_fitted=False))
    return binary

class Motion:
    def __init__(self):
        self.lib=ct.CDLL(str(TMP/'libtb1_motion.so'));self.lib.tb1_error.restype=ct.c_char_p
        d=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int64,flags='C_CONTIGUOUS')
        self.lib.tb1_predict.argtypes=[d,d,ct.c_int64,ct.c_int64,i,d,ct.c_int,ct.c_int64,ct.c_int64,d,i,ct.c_int,i]
    def predict(self,q,dq,stamp_ns,decision_ns,times,commands,latency_ns=20_000_000,max_age_ns=50_000_000):
        q=np.ascontiguousarray(q,float);dq=np.ascontiguousarray(dq,float);times=np.ascontiguousarray(times,np.int64);commands=np.ascontiguousarray(commands,float)
        if q.shape!=(7,) or dq.shape!=(7,) or commands.shape!=(len(times),7):raise ValueError('Invalid TB1 array shape')
        output=np.empty((10000,14));out_times=np.empty(10000,np.int64);metadata=np.empty(3,np.int64)
        count=self.lib.tb1_predict(q,dq,int(stamp_ns),int(decision_ns),times,commands,len(times),int(latency_ns),int(max_age_ns),output,out_times,len(output),metadata)
        if count<0:raise RuntimeError(self.lib.tb1_error().decode())
        return dict(times_ns=out_times[:count].copy(),q=output[:count,:7].copy(),command=output[:count,7:].copy(),
            state_age_ns=int(metadata[0]),brake_start_ns=int(metadata[1]),zero_command_ns=int(metadata[2]))

if __name__=='__main__':print(build())
