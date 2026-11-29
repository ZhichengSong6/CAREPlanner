"""Research-only material reserve indexed by simultaneous actual and reference speed."""
import bisect
import hashlib
import json
import math
from pathlib import Path

from unified_margin import EDGES,H,JOINTS,LINKS,Margin,UnsupportedSpeed


class MeasuredReferenceMargin:
    def __init__(self,rows,digest):
        self.rows=rows;self.edges=EDGES;self.sha256=digest

    @classmethod
    def load(cls,path,urdf_path,joint_names,hard_floor_m=H):
        raw=Path(path).read_bytes();d=json.loads(raw)
        if (d['schema']!='care_measured_reference_margin_offline_v1' or d['online_eligible'] is not False or
                tuple(d['joint_names'])!=tuple(joint_names) or tuple(joint_names)!=JOINTS or
                d['hard_floor_m']!=hard_floor_m or hard_floor_m!=H or tuple(d['speed_upper_mps'])!=EDGES or
                d['urdf_sha256']!=hashlib.sha256(Path(urdf_path).read_bytes()).hexdigest() or set(d['links'])!=set(LINKS)):
            raise ValueError('Invalid physical identity or axes for the measured/reference data')
        rows={}
        for link,r in d['links'].items():
            lever=r['lever_m'];cap=r['max_calibrated_speed_mps'];cells=r['cells']
            if (len(lever)!=7 or not all(math.isfinite(x) and x>=0 for x in lever) or not any(lever)
                    or not math.isfinite(cap) or not 0<=cap<=EDGES[-1] or len(cells)!=len(EDGES)
                    or any(len(c)!=len(EDGES) for c in cells)):
                raise ValueError('Invalid speed axes for '+link)
            parsed={}
            for m,row in enumerate(cells):
                for f,cell in enumerate(row):
                    if cell is None:continue
                    if cell['tracking_samples']<=0 or cell['stopping_samples']<=0:
                        raise ValueError('Unobserved empirical cell declared available')
                    e,s,radius,tau=(cell[k] for k in ('e_m','s_m','r_m','tau_s'))
                    if (not all(math.isfinite(y) and y>=0 for y in (e,s,radius,tau)) or abs((H+e+s)-radius)>1e-12
                            or any((p.e_m>e or p.s_m>s) for (a,b),p in parsed.items() if a<=m and b<=f)):
                        raise ValueError('Invalid or nonmonotone two-dimensional reserve for '+link)
                    parsed[m,f]=Margin(e,s,radius,tau)
            rows[link]=(tuple(lever),cap,parsed)
        return cls(rows,hashlib.sha256(raw).hexdigest())

    def at_speed(self,link,measured_speed,reference_speed):
        _,cap,cells=self.rows[link]
        if not all(math.isfinite(v) and 0<=v<=cap for v in (measured_speed,reference_speed)):
            raise UnsupportedSpeed('Measured or reference speed outside common cap for '+link)
        key=tuple(bisect.bisect_left(EDGES,v) for v in (measured_speed,reference_speed))
        if key not in cells:raise UnsupportedSpeed('No paired observations for '+link+' '+str(key))
        return cells[key]

    def at(self,link,measured_dq7,reference_dq7):
        if not all(len(q)==len(JOINTS) and all(map(math.isfinite,q)) for q in (measured_dq7,reference_dq7)):
            raise ValueError('Incomplete joint velocity in measured/reference pair')
        lever=self.rows[link][0]
        return self.at_speed(link,*(sum(a*abs(b) for a,b in zip(lever,q)) for q in (measured_dq7,reference_dq7)))
