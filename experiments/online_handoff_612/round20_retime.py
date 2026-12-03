"""Fixed-path retiming with interior polynomial cuts and continuous bound checks."""
import numpy as np
from numpy.polynomial.polynomial import polymul,polyder,polyval,polyroots
from round17_time import eliminate_next

def forward(s,rows,caps,start_rest=False,end_rest=False):
    limits=np.asarray(caps,dtype=float)**2
    if end_rest:limits[-1]=0.
    for i in reversed(range(len(s)-1)):limits[i]=eliminate_next(rows[i],limits[i+1],limits[i])
    x=np.zeros(len(s));x[0]=0. if start_rest else limits[0]
    for i,r in enumerate(rows):
        lo,hi=0.,limits[i+1]
        for a,b,c in r:
            residual=c-a*x[i]
            if b>1e-14:hi=min(hi,residual/b)
            elif b< -1e-14:lo=max(lo,residual/b)
            elif residual< -1e-8:raise ValueError('Acceleration reachable set empty')
        if hi<lo-1e-8:raise ValueError('Forward continuous-cut reachable set empty')
        x[i+1]=max(0,hi)
    speed=np.sqrt(x);den=speed[:-1]+speed[1:]
    if np.any(den<=1e-14):raise ValueError('Zero-speed nonzero path interval')
    return speed,np.r_[0.,np.cumsum(2*np.diff(s)/den)]

def solve(curve,s,cap,acceleration,velocity,max_passes=12):
    s=np.asarray(s);acceleration=np.broadcast_to(acceleration,(7,));velocity=np.broadcast_to(velocity,(7,));rows=[[] for _ in range(len(s)-1)];added=set()
    def cut(i,theta,j,kind):
        key=(i,round(float(theta),10),j,kind)
        if key in added:return
        added.add(key);h=s[i+1]-s[i];at=s[i]+theta*h;q1=curve(at,1)[j];q2=curve(at,2)[j]
        if kind=='acceleration':
            a=q2*(1-theta)-q1/(2*h);b=q2*theta+q1/(2*h)
            rows[i].extend([(a,b,acceleration[j]),(-a,-b,acceleration[j])])
        else:rows[i].append(((1-theta)*q1*q1,theta*q1*q1,velocity[j]**2))
    for i in range(len(rows)):
        for th in (0.,1.):
            for j in range(7):cut(i,th,j,'acceleration');cut(i,th,j,'velocity')
    history=[]
    for iteration in range(max_passes):
        speed,t=forward(s,rows,cap);x=speed**2;worst_a=worst_v=0.;violations=0
        for i,h in enumerate(np.diff(s)):
            q0=curve(s[i],1);q1=curve(s[i],2);q2=.5*curve(s[i]+.5*h,3);slope=(x[i+1]-x[i])/h
            for j in range(7):
                a=np.array([q1[j]*x[i]+.5*q0[j]*slope,2*q2[j]*x[i]+1.5*q1[j]*slope,2.5*q2[j]*slope])
                pp=[0.,h]
                if abs(a[2])>1e-30:
                    z=-a[1]/(2*a[2])
                    if 0<z<h:pp.append(z)
                for z in pp:
                    value=abs(polyval(z,a));worst_a=max(worst_a,value/acceleration[j])
                    if value>acceleration[j]*(1+1e-5):cut(i,z/h,j,'acceleration');violations+=1
                q=np.array([q0[j],q1[j],q2[j]]);v2=polymul(polymul(q,q),[x[i],slope]);pp=[0.,h]
                pp.extend(float(z.real) for z in polyroots(polyder(v2)) if abs(z.imag)<1e-8 and 0<z.real<h)
                for z in pp:
                    value=max(0.,polyval(z,v2))**.5;worst_v=max(worst_v,value/velocity[j])
                    if value>velocity[j]*(1+1e-5):cut(i,z/h,j,'velocity');violations+=1
        history.append(dict(iteration=iteration,time_s=float(t[-1]),maximum_acceleration_ratio=worst_a,maximum_velocity_ratio=worst_v,new_violations=violations))
        if not violations:return dict(path_speed=speed,time=t,history=history,continuous_bounds_passed=True)
    raise ValueError('Continuous kinematic cutting planes did not converge: '+str(history[-1]))

def sample(curve,s,speed,time,query):
    i=np.clip(np.searchsorted(time,query,'right')-1,0,len(time)-2);dt=np.asarray(query)-time[i]
    alpha=(speed[i+1]**2-speed[i]**2)/(2*(s[i+1]-s[i]));phase=s[i]+speed[i]*dt+.5*alpha*dt*dt;rate=speed[i]+alpha*dt
    q=curve(phase);v=curve(phase,1)*rate[:,None];a=curve(phase,2)*rate[:,None]**2+curve(phase,1)*alpha[:,None]
    return q,v,a,phase
