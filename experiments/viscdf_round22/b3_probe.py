"""Offline calls into the compiled production B3 monitor; no ROS master."""
import ctypes as ct
import json
import numpy as np
from common import ROOT,F0_SOURCE,STUDY,OUT,sha


class Probe:
    def __init__(self):
        file=ROOT/'.runtime_tmp/viscdf_round22/Fplus_build/native/b3_probe.so'
        meta=json.loads((OUT/'build/b3_probe.json').read_text())
        if sha(file)!=meta['sha256']:raise RuntimeError('Unregistered B3 probe')
        self.lib=ct.CDLL(str(file));d=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
        self.lib.b3_probe_error.restype=ct.c_char_p
        self.lib.b3_probe_init.argtypes=[ct.c_char_p]*5
        self.lib.b3_probe_distances.argtypes=[d,ct.c_int,d,ct.c_int,d]
        self.lib.b3_probe_predict.argtypes=[d,d,i,ct.c_int,d]
        self.lib.b3_probe_audit.argtypes=[d,ct.c_int,i,ct.c_int,d]
        geometry=F0_SOURCE/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'
        table=OUT/'B3/brake_table_B3.json'
        args=[str(table),sha(table),str(geometry),str(geometry),str(STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json')]
        self.check(self.lib.b3_probe_init(*[a.encode() for a in args]))
        self.table=json.loads(table.read_text());self.nodes=np.array(self.table['speed_upper_mps']);self.links=list(self.table['links'])
        self.levers=np.array([self.table['links'][l]['lever_m'] for l in self.links]);self.sha=sha(file)
    def check(self,result):
        if result:raise RuntimeError(self.lib.b3_probe_error().decode())
    def distances(self,q,p):
        q=np.ascontiguousarray(np.atleast_2d(q),dtype=float);p=np.ascontiguousarray(np.atleast_2d(p),dtype=float)
        out=np.empty((len(q),len(p),7));self.check(self.lib.b3_probe_distances(q,len(q),p,len(p),out));return out
    def predict(self,q,dq,ids):
        out=np.empty(1);ids=np.ascontiguousarray(ids,dtype=np.int32)
        self.check(self.lib.b3_probe_predict(np.ascontiguousarray(q,float),np.ascontiguousarray(dq,float),ids,len(ids),out));return float(out[0])
    def values(self,dq):
        speed=self.levers@abs(np.asarray(dq));bins=np.searchsorted(self.nodes,speed)
        return np.array([[self.table['links'][l][key][b] for key in ('e_m','s_m','r_m')] for l,b in zip(self.links,bins)])
    def audit(self,knots,ids):
        rows=np.ascontiguousarray(knots,float);ids=np.ascontiguousarray(ids,np.int32);out=np.empty(12)
        self.check(self.lib.b3_probe_audit(rows,len(rows),ids,len(ids),out));return dict(safe=bool(out[0]),intervals=int(out[1]),centers=int(out[2]),
            blocker_link=None if out[3]<0 else self.links[int(out[3])],blocker_interval=int(out[4]),required_m=float(out[5]),distance_lower_m=float(out[6]),
            blocker_time_s=float(out[7]),point=out[8:11].tolist(),has_blocker=bool(out[11]),reason=self.lib.b3_probe_error().decode())


if __name__=='__main__':
    p=Probe();print('B3 production probe loaded',p.sha,p.links)
