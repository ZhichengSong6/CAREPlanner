"""Offline/bench adapter to the same native motion and UNKNOWN proof code."""
import ctypes as ct
import json
import numpy as np
from round24_common import OUT,TMP,F0_SOURCE,STUDY,sha

class Forecast:
    _active_key=None
    def __init__(self,role,artifact="tb2_forecast"):
        if role not in ("M","S"):raise ValueError("Explicit TB2 role required")
        self.role=role
        if artifact not in ('tb2_forecast','tb2_reference','tb2_online'):raise ValueError('Unknown frozen forecast artifact')
        if artifact=='tb2_online':
            metadata=json.loads((OUT/'P3/final_build.json').read_text())['actors']['online'];binary=__import__('pathlib').Path(metadata['file'])
        else:
            binary=TMP/('TB2_native/'+artifact+'.so');metadata=json.loads((OUT/('TB2/native_build/'+artifact+'.json')).read_text())
        if sha(binary)!=metadata['sha256']:raise RuntimeError('Native TB1 forecast adapter changed')
        self.library=ct.CDLL(str(binary));self.library.tb1_forecast_error.restype=ct.c_char_p
        array=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
        integer=np.ctypeslib.ndpointer(np.int64,flags='C_CONTIGUOUS')
        byte=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')
        self.library.tb1_forecast_init.argtypes=[ct.c_char_p]*6
        self.library.tb1_forecast.argtypes=[array,array,ct.c_int64,ct.c_int64,integer,array,ct.c_int,byte,array]
        self.library.tb1_boundary.argtypes=[array,array,ct.c_int64,ct.c_int64,integer,array,ct.c_int,ct.c_uint64,array]
        self.library.tb1_reference_audit.argtypes=[integer,array,array,ct.c_int,byte,ct.c_int64,array]
        parameter=OUT/'TB2'/('e_'+role+'.json');primitive=F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'
        mask=STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json'
        self.parameter_sha256=sha(parameter)
        self.binary_sha256=sha(binary)
        key=(sha(binary),role,self.parameter_sha256)
        if Forecast._active_key is not None and Forecast._active_key!=key:raise RuntimeError('TB2 role/parameters already loaded; use a separate process')
        args=[str(parameter),self.parameter_sha256,str(primitive),str(primitive),str(mask),role]
        if Forecast._active_key is None:
            if self.library.tb1_forecast_init(*[s.encode() for s in args]):self.failure()
            Forecast._active_key=key
    def failure(self):raise RuntimeError(self.library.tb1_forecast_error().decode())
    @staticmethod
    def inputs(q,dq,times,commands):
        q=np.ascontiguousarray(q,float);dq=np.ascontiguousarray(dq,float)
        times=np.ascontiguousarray(times,np.int64);commands=np.ascontiguousarray(commands,float)
        if q.shape!=(7,) or dq.shape!=(7,) or commands.shape!=(len(times),7):raise ValueError('TB1 native adapter dimensions')
        return q,dq,times,commands
    def evaluate(self,q,dq,state_ns,decision_ns,times,commands,states):
        if self.role!="M":raise RuntimeError("Measured-state monitoring requires M")
        q,dq,times,commands=self.inputs(q,dq,times,commands);states=np.ascontiguousarray(states,np.uint8).reshape(-1)
        if states.shape!=(33212,):raise ValueError('TB1 lattice dimensions')
        result=np.empty(23,float)
        if self.library.tb1_forecast(q,dq,state_ns,decision_ns,times,commands,len(times),states,result):self.failure()
        return dict(raw_lower_m=float(result[0]),tube_lower_m=float(result[1]),blocker_link_index=int(result[2]),
            blocker_point=result[3:6].tolist(),raw_budget_remaining=int(result[6]),tube_budget_remaining=int(result[7]),
            geometric_source_speed_upper_mps=result[8:15].tolist(),tube_blocker_link_index=int(result[15]),
            tube_blocker_point=result[16:19].tolist(),tube_blocker_distance_m=float(result[19]),
            tube_blocker_required_m=float(result[20]),tube_origin_interval_pad_m=float(result[21]),tube_trajectory_time_s=float(result[22]))
    def boundary(self,q,dq,state_ns,decision_ns,times,commands,seed):
        q,dq,times,commands=self.inputs(q,dq,times,commands);result=np.empty(4,float)
        code=self.library.tb1_boundary(q,dq,state_ns,decision_ns,times,commands,len(times),seed,result)
        if code==2:return None
        if code:self.failure()
        return dict(point=result[:3].tolist(),cell=int(result[3]))
    def audit(self,relative_ns,q,v,states,now=1_000_000_000):
        if self.role!="S":raise RuntimeError("Reference signoff requires S")
        relative_ns=np.ascontiguousarray(relative_ns,np.int64);q=np.ascontiguousarray(q,float);v=np.ascontiguousarray(v,float)
        states=np.ascontiguousarray(states,np.uint8).reshape(-1)
        if q.shape!=(len(relative_ns),7) or v.shape!=q.shape or states.shape!=(33212,):raise ValueError('TB1 reference adapter dimensions')
        result=np.empty(13,float)
        if self.library.tb1_reference_audit(relative_ns,q,v,len(q),states,now,result):self.failure()
        return dict(safe=bool(result[0]),stop_origin_intervals=int(result[1]),geometry_intervals=int(result[2]),budget_remaining=int(result[3]),
            minimum_slack_m=None if not np.isfinite(result[4]) else float(result[4]),has_blocker=bool(result[5]),blocker_link_index=int(result[6]),blocker_point=result[7:10].tolist(),blocker_trajectory_time_s=float(result[10]),blocker_distance_m=float(result[11]),blocker_required_m=float(result[12]),reason=self.library.tb1_forecast_error().decode())
