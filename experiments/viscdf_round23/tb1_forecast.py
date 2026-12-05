"""Offline/bench adapter to the same native motion and UNKNOWN proof code."""
import ctypes as ct
import json
import numpy as np
from round23_common import OUT,TMP,F0_SOURCE,STUDY,sha

class Forecast:
    def __init__(self):
        binary=TMP/'TB1_native/tb1_forecast.so';metadata=json.loads((OUT/'TB1/native_build/tb1_forecast.json').read_text())
        if sha(binary)!=metadata['sha256']:raise RuntimeError('Native TB1 forecast adapter changed')
        self.library=ct.CDLL(str(binary));self.library.tb1_forecast_error.restype=ct.c_char_p
        array=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
        integer=np.ctypeslib.ndpointer(np.int64,flags='C_CONTIGUOUS')
        byte=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')
        self.library.tb1_forecast_init.argtypes=[ct.c_char_p]*5
        self.library.tb1_forecast.argtypes=[array,array,ct.c_int64,ct.c_int64,integer,array,ct.c_int,byte,array]
        self.library.tb1_boundary.argtypes=[array,array,ct.c_int64,ct.c_int64,integer,array,ct.c_int,ct.c_uint64,array]
        self.library.tb1_reference_audit.argtypes=[integer,array,array,ct.c_int,byte,ct.c_int64,array]
        parameter=OUT/'TB1/parameters.json';primitive=F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'
        mask=STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json'
        self.parameter_sha256=sha(parameter)
        args=[str(parameter),self.parameter_sha256,str(primitive),str(primitive),str(mask)]
        if self.library.tb1_forecast_init(*[s.encode() for s in args]):self.failure()
    def failure(self):raise RuntimeError(self.library.tb1_forecast_error().decode())
    @staticmethod
    def inputs(q,dq,times,commands):
        q=np.ascontiguousarray(q,float);dq=np.ascontiguousarray(dq,float)
        times=np.ascontiguousarray(times,np.int64);commands=np.ascontiguousarray(commands,float)
        if q.shape!=(7,) or dq.shape!=(7,) or commands.shape!=(len(times),7):raise ValueError('TB1 native adapter dimensions')
        return q,dq,times,commands
    def evaluate(self,q,dq,state_ns,decision_ns,times,commands,states):
        q,dq,times,commands=self.inputs(q,dq,times,commands);states=np.ascontiguousarray(states,np.uint8).reshape(-1)
        if states.shape!=(33212,):raise ValueError('TB1 lattice dimensions')
        result=np.empty(15,float)
        if self.library.tb1_forecast(q,dq,state_ns,decision_ns,times,commands,len(times),states,result):self.failure()
        return dict(raw_lower_m=float(result[0]),tube_lower_m=float(result[1]),blocker_link_index=int(result[2]),
            blocker_point=result[3:6].tolist(),raw_budget_remaining=int(result[6]),tube_budget_remaining=int(result[7]),
            geometric_source_speed_upper_mps=result[8:15].tolist())
    def boundary(self,q,dq,state_ns,decision_ns,times,commands,seed):
        q,dq,times,commands=self.inputs(q,dq,times,commands);result=np.empty(4,float)
        code=self.library.tb1_boundary(q,dq,state_ns,decision_ns,times,commands,len(times),seed,result)
        if code==2:return None
        if code:self.failure()
        return dict(point=result[:3].tolist(),cell=int(result[3]))
    def audit(self,relative_ns,q,v,states,now=1_000_000_000):
        relative_ns=np.ascontiguousarray(relative_ns,np.int64);q=np.ascontiguousarray(q,float);v=np.ascontiguousarray(v,float)
        states=np.ascontiguousarray(states,np.uint8).reshape(-1)
        if q.shape!=(len(relative_ns),7) or v.shape!=q.shape or states.shape!=(33212,):raise ValueError('TB1 reference adapter dimensions')
        result=np.empty(6,float)
        if self.library.tb1_reference_audit(relative_ns,q,v,len(q),states,now,result):self.failure()
        return dict(safe=bool(result[0]),stop_origin_intervals=int(result[1]),geometry_intervals=int(result[2]),budget_remaining=int(result[3]),
            minimum_slack_m=None if not np.isfinite(result[4]) else float(result[4]),has_blocker=bool(result[5]),reason=self.library.tb1_forecast_error().decode())
