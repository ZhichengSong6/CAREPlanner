import numpy as np
from scipy.interpolate import CubicSpline
from round20_retime import solve,sample
from round18_time import solve_group

def run():
    curve=CubicSpline([0.,1.],np.array([[0.]*7,[1.]*7]),bc_type=((1,np.zeros(7)),(1,np.zeros(7))))
    s=np.linspace(0,1,501);cap=np.full(len(s),100.)
    result=solve(curve,s,cap,np.full(7,.5*(1-1e-4)),np.full(7,2.))
    assert 2*np.sqrt(2)<=result['time'][-1]<=2*np.sqrt(2)*1.01
    q,v,a,_=sample(curve,s,result['path_speed'],result['time'],np.linspace(0,result['time'][-1],10001))
    assert abs(a).max()<=.5 and abs(v).max()<=2
    model={'links':{'link1':{'lever_m':[1.]*7,'max_calibrated_speed_mps':1.,'r_m':[.005,.01]}},'hard_floor_m':.005,'speed_upper_mps':[0.,1.]}
    data=dict(q=np.zeros((3,7)),s=np.array([0.,5.,10.]),qs=np.ones((3,7)),qss=np.zeros((3,7)),length_weights=np.array([.3,.7]),include_zero_speed_caps=True,zero_endpoint_tangents=True)
    r=solve_group(data,np.array([[.1],[.1],[.001]]),model,'T1',np.full(7,.5),np.full(7,2.))
    assert abs(r['infeasible_length_fraction']-.7)<1e-12
    print('R20 continuous interior kinematics and dimensionally-correct path fractions: PASS')

if __name__=='__main__':run()
