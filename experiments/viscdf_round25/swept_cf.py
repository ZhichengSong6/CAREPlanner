"""Isolated, serial delay-family CF diagnostics on the same18 causal inputs."""
import ctypes as ct,sys
import numpy as np
from round25_common import *
import cf_methods
from fit_methods import evaluate

class Model(cf_methods.Model):
    instances=[]
    def __init__(self,method):
        root=OUT/'TB_D2';path=root/'methods'/method/'parameters.json'
        self.model=json.loads(path.read_text());self.parameter_sha256=sha(path);self.unsupported_times=set();self.wall=[];self.supported_wall=[]
        registration=json.loads((root/'registration.json').read_text());self.delays=np.ascontiguousarray(registration['latencies_ns'],np.int64)
        build=json.loads((root/'CF/build.json').read_text());self.binary_sha256=sha(build['file'])
        if self.binary_sha256!=build['sha256']:raise RuntimeError('Delay-family binary changed')
        self.lib=ct.CDLL(build['file']);self.lib.tb3_error.restype=ct.c_char_p
        f=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int64,flags='C_CONTIGUOUS');b=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')
        self.lib.tb3_init.argtypes=[ct.c_char_p]*5;self.lib.tb3_velocity.argtypes=[f,i,f,ct.c_int,ct.c_int64,f]
        self.lib.tbd2_forecast.argtypes=[f,f,ct.c_int64,ct.c_int64,i,f,ct.c_int,b,f,i,ct.c_int,f]
        init=root/'CF/geometry_initialization.json';primitive=F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf';mask=STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json'
        if self.lib.tb3_init(*[s.encode()for s in(str(init),sha(init),str(primitive),str(primitive),str(mask))]):self.failure()
        native=self.lib.tbd2_forecast
        def call(*args):return native(*args[:-1],self.delays,len(self.delays),args[-1])
        self.lib.tb3_forecast=call
        self.instances.append(self)
    def evaluate(self,*args):
        began=time.perf_counter_ns();result=super().evaluate(*args)
        elapsed=(time.perf_counter_ns()-began)/1e6;self.wall.append(elapsed)
        if not result.get('unsupported_fail_closed'):self.supported_wall.append(elapsed)
        return result

def run(method):
    cf_methods.run(method,model_factory=Model,revision_root=OUT/'TB_D2/CF')
    models=Model.instances;values=np.asarray([v for m in models for v in m.wall]);supported=np.asarray([v for m in models for v in m.supported_wall])
    timing=OUT/'TB_D2/CF'/method/'timing.json'
    if not len(values)and timing.exists():
        save(timing.parent/('no_new_timing_'+str(time.time_ns())+'.json'),dict(method=method,new_calls=0,
            existing_timing_sha256=sha(timing),existing_timing_preserved=True,
            scope='All matching numerical results were cached; do not replace real earlier measurements with null percentiles.'))
        return
    save(timing,dict(method=method,calls=len(values),parameter_sha256=models[-1].parameter_sha256,native_binary_sha256=models[-1].binary_sha256,
        p50_ms=None if not len(values)else float(np.percentile(values,50)),p99_ms=None if not len(values)else float(np.percentile(values,99)),
        maximum_ms=None if not len(values)else float(values.max()),delays_ns=models[-1].delays.tolist(),
        supported_full_sweep_calls=len(supported),supported_p50_ms=None if not len(supported)else float(np.percentile(supported,50)),
        supported_p99_ms=None if not len(supported)else float(np.percentile(supported,99)),supported_maximum_ms=None if not len(supported)else float(supported.max()),
        scope='Actual serial18-window offline CF calls: state/velocity/error lookup plus every delay-family continuous sweep-vs-map check.2 CPU threads/MKL; not an online-qualified monitor benchmark.',qualified=False))

if __name__=='__main__':
    with allocation('Round25 diagnostic delay-family CF '+sys.argv[1]):run(sys.argv[1])
