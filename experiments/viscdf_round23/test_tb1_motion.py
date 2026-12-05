"""Model integration tests only; never substitutes for stock physical trials."""
import numpy as np
from tb1_motion import build,Motion
from round23_common import OUT,save

def run():
    build();m=Motion();zero=np.zeros(7);decision=1_000_000_000;cases=[]
    def check(name,condition):
        if not condition:raise AssertionError(name)
        cases.append(name)
    r=m.predict(zero,zero,decision,decision,[decision],[zero])
    check('rest stays at measured pose',np.array_equal(r['q'],np.zeros_like(r['q'])))
    v=np.array([.3,-.3,.4,-.4,.6,-.6,.6])
    r=m.predict(zero,v,decision,decision,[decision],[v])
    a=np.array([3.,3.,4.,4.,6.,6.,6.])
    # Ten limiter decrements, first at brake arrival, no continuous-time shortcut.
    expected=v*.02+np.sign(v)*a*.01*.01*sum(range(10))
    check('100Hz zero-order hold braking displacement',np.allclose(r['q'][-1],expected,rtol=0,atol=1e-14))
    check('first decrement at brake arrival',np.allclose(r['command'][20],v-np.sign(v)*a*.01,rtol=0,atol=1e-15))
    # IEEE subtraction may retain a sub-ulp velocity for one extra cycle,
    # exactly as the production max(0, abs(v)-a*dt) limiter does.
    check('zero time includes at most one floating residual tick',decision+110_000_000<=r['zero_command_ns']<=decision+120_000_000)
    check('full1ms output sampling',np.all(np.diff(r['times_ns'])==1_000_000))
    check('final stationary hold',np.allclose(r['q'][-51:],r['q'][-1],rtol=0,atol=1e-14))
    r=m.predict(zero,v,decision-5_000_000,decision,[decision-5_000_000],[v])
    check('aged state forwarded by issued command',np.allclose(r['q'][0],v*.005,rtol=0,atol=1e-14))
    check('state age metadata',r['state_age_ns']==5_000_000)
    r=m.predict(zero,v,decision,decision,[decision,decision+10_000_000],[v,-v])
    check('known in-flight reversal integrated through latency',np.allclose(r['q'][20],zero,rtol=0,atol=1e-14))
    check('braking follows in-flight reversal',np.all(r['q'][-1]*v<0))
    tiny=np.full(7,1e-8);r=m.predict(zero,tiny,decision,decision,[decision],[tiny],latency_ns=0)
    check('nearzero command brakes immediately',np.array_equal(r['q'],np.zeros_like(r['q'])))
    for name,stamp,times,cmd in [
        ('stale state rejected',decision-51_000_000,[decision-51_000_000],[v]),
        ('future state rejected',decision+1,[decision],[v]),
        ('uncovered history rejected',decision,[decision+1],[v]),
        ('nonmonotone history rejected',decision,[decision,decision],[v,v]),
        ('out of domain command rejected',decision,[decision],[np.full(7,10.)]),
        ('nonfinite command rejected',decision,[decision],[np.full(7,np.nan)])]:
        try:m.predict(zero,zero,stamp,decision,times,cmd)
        except RuntimeError:check(name,True)
        else:raise AssertionError(name)
    save(OUT/'TB1/integration_tests.json',dict(passed=True,cases=cases,n=len(cases),
        physical_qualification=False,description='Single C++ implementation event integration and fail-closed input tests only'))
    print('TB1 integration tests',len(cases),'passed; physical qualification still false')

if __name__=='__main__':run()
