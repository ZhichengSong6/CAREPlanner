import numpy as np
from round19_upper_guard import vertex_stop

def run():
    rng=np.random.default_rng(629991)
    for count in (1,3,7):
        lever=rng.uniform(.01,1.,count)
        for speed in (0.,.01,.1,.3,2*sum(lever)):
            bound=vertex_stop(lever,speed,.071)
            for _ in range(300):
                u=rng.uniform(0,2,count);u*=min(1.,speed/max(float(u@lever),1e-20))
                b=u+.5*.071
                travel=u*.071+.25*.071**2+b*b
                assert float(travel@lever)<=bound+1e-10
    assert vertex_stop([1.],.1,0.)==.1**2
    print('R19 analytic whole-bin guard dominates300 random feasible allocations per case: PASS')
if __name__=='__main__':run()
