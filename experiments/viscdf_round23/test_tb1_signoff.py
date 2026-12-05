"""UNRUN P3 probe scaffold: mid-interval and brake-tail intersections.

Round23 skipped P3 after both TB1 batches failed; no result is claimed here.
"""
import ctypes as ct
import json
import time
import numpy as np
from round23_common import OUT,TMP,F0_SOURCE,STUDY,save,sha
from tb1_forecast import Forecast
from tb1_motion import Motion

def run():
    forecast=Forecast();motion=Motion();geometry=ct.CDLL(str(TMP/'TB1_native/window_geometry.so'))
    floating=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');byte=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS');integer=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    geometry.wg_init.argtypes=[ct.c_char_p];geometry.wg_batch.argtypes=[floating,ct.c_int,byte,integer,ct.c_int,floating,integer,integer]
    primitive=F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'
    if geometry.wg_init(str(primitive).encode()):raise RuntimeError('S1 geometry probe initialization failed')
    mask=json.loads((STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json').read_text())
    excluded=np.asarray([np.ravel_multi_index(row['index'],(38,38,23)) for row in mask['voxels']],np.int32)
    def gaps(q,states):
        q=np.ascontiguousarray(q,float);out=np.empty(len(q));ids=np.empty(len(q),np.int32);links=np.empty(len(q),np.int32)
        if geometry.wg_batch(q,len(q),states,excluded,len(excluded),out,ids,links):raise RuntimeError('S1 geometry query failed')
        return out,ids
    free=np.ones(33212,np.uint8);probes=[]
    # Old actual F0-derived calibration poses supply nonvertical arm geometry.
    design=json.loads((OUT/'TB1/fit/design.json').read_text())['rows']
    def one(kind):
        for source in design[:30]:
            q=np.asarray(source['q0']);direction=1. if q[0]<1. else -1.;v=np.zeros(7);v[0]=1.5*direction
            if kind=='between_nodes':
                times=np.array([0,1_000_000_000],np.int64);reference=np.stack((q,q+v));target=q+.5*v
            else:
                times=np.array([0,20_000_000],np.int64);reference=np.stack((q,q+.02*v))
                stop=motion.predict(reference[-1],v,0,0,[0],[v],latency_ns=json.loads((OUT/'TB1/parameters.json').read_text())['latency_ns'])
                target=stop['q'][-1]
            velocities=np.stack((v,v));remaining=np.zeros(33212,np.uint8)
            for attempt in range(250):
                _,ids=gaps(target[None],remaining);cell=int(ids[0]);remaining[cell]=1
                injected=free.copy();injected[cell]=0
                endpoint_gap,_=gaps(reference,injected)
                if endpoint_gap.min()<.12:continue
                result=forecast.audit(times,reference,velocities,injected)
                expected='TB1_reference_unknown_margin' if kind=='between_nodes' else 'TB1_stop_origin_interval_unknown_margin'
                if not result['safe'] and result['has_blocker'] and result['reason']==expected:
                    return dict(kind=kind,passed=True,source_index=source['index'],cell=cell,endpoint_minimum_distance_m=float(endpoint_gap.min()),
                        reference_times_ns=times.tolist(),reference_q=reference.tolist(),reference_v=velocities.tolist(),audit=result)
        raise RuntimeError('Could not construct the independent S1 adversarial probe '+kind)
    q=np.asarray(design[0]['q0']);times=np.array([0,200_000_000],np.int64);reference=np.stack((q,q));v=np.zeros((2,7))
    start=time.monotonic();result=forecast.audit(times,reference,v,free)
    probes.append(dict(kind='whole_hold_all_known',passed=result['safe'] and result['stop_origin_intervals']>=20,audit=result,wall_s=time.monotonic()-start))
    probes.append(one('between_nodes'));probes.append(one('brake_tail'))
    output=dict(passed=all(r['passed'] for r in probes),physical_qualification=False,rows=probes,parameter_sha256=forecast.parameter_sha256,
        scope='Independent lattice-cell construction using retained primitive geometry. The node-only endpoints are at least120mm away while the interior sweep or subsequent brake tail fails. This does not replace S2–S4 stock physical tests.')
    save(OUT/'TB1/S1_probes.json',output);print('S1 probes',output['passed'],[(r['kind'],r['passed']) for r in probes],flush=True)
    return output

if __name__=='__main__':
    from exclusive_compute import allocation
    with allocation('offline TB1 S1 probes'):run()
