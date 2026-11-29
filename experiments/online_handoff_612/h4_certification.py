"""Complete centre blockers and a conservative continuous certificate for each straight joint segment."""

import ctypes as ct
from bisect import bisect_left
from dataclasses import dataclass
from functools import lru_cache
import math
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

import numpy as np

from h4_scene import replay
from oracle_path import LINKS
from oracle_ray_model import digest
from unified_margin import UnsupportedSpeed

FLAGS=('outside_grid','physical_ground','nonadjacent_self_contact','independent_world_contact')
SPEEDS=(.10,.025,.008)


def motion_knots(times):
    """A triangular profile can produce two representations of the same apex."""
    times=np.unique(times)
    return times[np.r_[True,np.diff(times)>1e-12]]


@lru_cache(1)
def blocker_library():
    src=Path(__file__).with_name('h4_blockers.cpp')
    key=digest(src.read_bytes()+src.with_name('oracle_clearance.cpp').read_bytes())[:16]
    path=Path(tempfile.gettempdir())/('care_h4_blockers_'+str(os.getuid())+'_'+key+'.so')
    if not path.exists():
        fd,tmp=tempfile.mkstemp(suffix='.so',dir=path.parent);os.close(fd)
        try:
            opts=shlex.split(subprocess.check_output(['pkg-config','--cflags','--libs','fcl'],text=True))
            subprocess.run(['c++','-std=c++14','-O3','-fPIC','-shared',str(src),'-o',tmp]+opts,check=True)
            os.replace(tmp,path)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
    obj=ct.CDLL(str(path));f=obj.h4_blocking_cells
    d=np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
    b=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')
    f.argtypes=[d,i,d,i,ct.c_int,ct.c_int,i,d,ct.c_double,d,d,b,b]
    f.restype=ct.c_int
    f.self_overlap=obj.h4_self_overlap
    f.self_overlap.argtypes=[d,i,d,i,ct.c_int,i];f.self_overlap.restype=ct.c_double
    return f


class Motion:
    """Synchronized rest-to-rest symmetric trapezoid with continuous finite joint acceleration."""
    accel=.5

    def __init__(self,a,b,speed):
        self.a=np.asarray(a);self.b=np.asarray(b)
        self.delta=self.b-self.a
        self.length=float(np.max(abs(self.delta)))
        self.unit=self.delta/max(self.length,1.e-40)
        self.peak=min(speed,math.sqrt(self.accel*self.length))
        self.ramp=self.peak/self.accel
        self.duration=self.length/self.peak+self.ramp if self.peak else 0.

    def sample(self,ts):
        t=np.clip(np.asarray(ts),0.,self.duration)
        speed=np.minimum(self.peak,self.accel*np.minimum(t,self.duration-t))
        travel=np.where(t<self.ramp,.5*self.accel*t*t,np.where(t>self.duration-self.ramp,
                self.length-.5*self.accel*(self.duration-t)**2,self.peak*(t-.5*self.ramp)))
        return self.a+travel[...,None]*self.unit,speed[...,None]*self.unit


@dataclass
class Requirements:
    u: np.ndarray
    o: np.ndarray
    umask: np.ndarray
    omask: np.ndarray
    issues: tuple
    duration: float
    knots: int
    speed: float

    def blocked(self,state):
        return self.u[state[self.u]==0],self.o[state[self.o]==2]

    def allowed(self,state):
        return not self.issues and not np.any(state[self.u]==0) and not np.any(state[self.o]==2)

    def describe(self,state):
        u,o=self.blocked(state)
        def pairs(indices,all_cells,masks):
            return [[int(k),int(m)] for k,m in zip(indices,masks[np.searchsorted(all_cells,indices)])]
        return dict(unknown_cells_and_link_bits=pairs(u,self.u,self.umask),occupied_cells_and_link_bits=pairs(o,self.o,self.omask),
                    issues=list(self.issues),duration_s=self.duration,peak_joint_speed_rad_s=self.speed,
                    continuous_intervals=self.knots,passes=self.allowed(state))


class Contract:
    def __init__(self,scene,phase_table=None):
        self.scene=scene;self.phase_table=phase_table
        self.name='h2' if phase_table is not None else 'g2'
        self.sdf=blocker_library()
        self.lever=np.array([[0.]*7]+[scene.material_levers[link] for link in LINKS[1:]])
        if phase_table is None:self.table=scene.unified
        else:
            from phase_envelope import PhaseEnvelope
            self.table=PhaseEnvelope.load(phase_table,scene.collision,scene.optics.robot.joints)
        self.settle=getattr(self.table,'t_settle_s',0.)
        self.start=getattr(self.table,'t_start_s',0.)
        self.old=np.array([0.]+[max(0.,scene.cert.old[i]-.005) for i in LINKS[1:]])
        self.mode=self.name

    def probed_margins(self,speed,phases):
        return self._margins(tuple(speed),tuple(phases))

    @lru_cache(maxsize=8192)
    def phase_interval_radii(self,first,last,phases):
        out=np.zeros(8)
        for i,link in enumerate(LINKS[1:],1):
            for phase in phases:
                rows=self.table.rows[link]['phases'][phase]
                for j in range(first[i-1],last[i-1]+1):
                    if rows[j] is None:
                        raise UnsupportedSpeed(f'No empirical phase support for {link}/{phase} bin {j}')
                    out[i]=max(out[i],rows[j]['r_m'])
        return np.column_stack([out,out+self.old])

    def phased_interval(self,minimum,maximum,phases):
        lo=self.lever[1:]@minimum;hi=self.lever[1:]@maximum
        for link,v in zip(LINKS[1:],hi):
            if v>self.table.rows[link]['max_calibrated_speed_mps']:
                raise UnsupportedSpeed(f'No empirical phase support for {link} at {v}')
        edges=self.table.edges
        return self.phase_interval_radii(tuple(bisect_left(edges,v) for v in lo),
                tuple(bisect_left(edges,v) for v in hi),phases)

    @lru_cache(maxsize=32768)
    def _margins(self,speed,phases):
        a=np.zeros(8)
        if self.name=='g2':
            for i,link in enumerate(LINKS[1:],1):a[i]=self.table.at(link,speed).r_m
        else:
            for i,link in enumerate(LINKS[1:],1):
                a[i]=max(self.table.at(link,speed,phase).r_m for phase in phases)
        return np.column_stack([a,a+self.old])

    def full_speed_margins(self):
        out=np.zeros(8);missing=[]
        for i,link in enumerate(LINKS[1:],1):
            if self.name=='g2':
                out[i]=self.table.at_speed(link,self.table.rows[link][1]).r_m
            else:
                row=self.table.rows[link]
                vcap=row['max_calibrated_speed_mps']
                for phase,rows in row['phases'].items():
                    for j,r in enumerate(rows):
                        if j>0 and self.table.edges[j-1]>=vcap:continue
                        if phase=='hold' and j>0:continue
                        if r is None:missing.append([link,phase,j])
                        else:out[i]=max(out[i],r['r_m'])
        return np.column_stack([out,out+self.old]),missing

    def collect(self,qs,margins,sweeps,duration=0.,speed=0.):
        s=self.scene;c=s.cert;op=s.optics
        u=np.zeros(replay.N,np.uint8);o=u.copy();flag=0
        if np.any(qs<c.lower) or np.any(qs>c.upper):
            return self.failed('joint_limit',duration,speed)
        bodies=op.frames(qs)[0]
        for body,margin,bound in zip(bodies,margins,sweeps):
            frames=np.ascontiguousarray(np.concatenate((body,op.env)))
            flag|=self.sdf(frames,op.kinds,op.sizes,c.owners,len(frames),op.nbody,c.dims,
                           replay.LO,replay.RES,np.ascontiguousarray(margin),np.ascontiguousarray(bound),u,o)
        ui=np.flatnonzero(u);oi=np.flatnonzero(o)
        return Requirements(ui,oi,u[ui],o[oi],tuple(f for j,f in enumerate(FLAGS) if flag&(1<<j)),duration,len(qs),float(speed))

    @staticmethod
    def failed(reason,duration,speed):
        z=np.empty(0,np.int32)
        return Requirements(z,z,z,z,(str(reason),),duration,0,float(speed))

    def rest(self,q,override=None):
        try:m=self.probed_margins(np.zeros(7),('hold',)) if override is None else override
        except UnsupportedSpeed as e:return self.failed(e,0.,0.)
        return self.collect(np.atleast_2d(q),[m],[np.zeros(8)])

    def edge(self,a,b,speed,step=.0075):
        move=Motion(a,b,speed)
        if not move.duration:return self.rest(a)
        # Each midpoint represents the full closed interval. For every material
        # point the absolute joint displacement multiplied by the calibrated
        # geometric lever bounds its motion throughout that interval.
        dt=step/(max(1e-20,np.linalg.norm(move.unit)*move.peak))
        n=max(1,math.ceil(move.duration/dt))
        tt=motion_knots(np.clip(np.r_[np.linspace(0,move.duration,n+1),move.ramp,
                  move.duration-move.ramp,self.start],0.,move.duration))
        lo,hi=tt[:-1],tt[1:];mid=(lo+hi)/2
        q,dq=move.sample(mid);left,vl=move.sample(lo);right,vr=move.sample(hi)
        radii=np.maximum(abs(q-left),abs(q-right))@self.lever.T
        speed_abs=np.maximum.reduce([abs(dq),abs(vl),abs(vr)])
        margins=[]
        try:
            spans=None
            if self.name=='h2':
                from phase_envelope import signed_phase_spans,covering_phases
                signed_times=motion_knots([0.,move.ramp,move.duration-move.ramp,move.duration,move.duration+self.settle])
                signed_q,signed_v=move.sample(signed_times)
                knots=[dict(t_s=t,q=p,v=v) for t,p,v in zip(signed_times,signed_q,signed_v)]
                spans=signed_phase_spans(knots,self.settle,self.start)
            for l,h,floor,peak in zip(lo,hi,np.minimum(abs(vl),abs(vr)),speed_abs):
                if spans is None:
                    margins.append(self.probed_margins(peak,('cruise',)))
                    continue
                phases=tuple(p for p in covering_phases(spans,l,h) if p!='hold')
                if not phases:
                    raise ValueError('No moving signed phase on a nonconstant motion interval')
                margins.append(self.phased_interval(floor,peak,phases))
            if self.name=='h2':
                # Waiting for the zero-speed settling timer still belongs to decel.
                q=np.vstack([q,b]);radii=np.vstack([radii,np.zeros(8)])
                margins.append(self.probed_margins(np.zeros(7),('decel',)))
            q=np.vstack([q,b]);radii=np.vstack([radii,np.zeros(8)])
            margins.append(self.probed_margins(np.zeros(7),('hold',)))
        except UnsupportedSpeed as e:return self.failed(e,move.duration,speed)
        return self.collect(q,margins,radii,move.duration,move.peak)
