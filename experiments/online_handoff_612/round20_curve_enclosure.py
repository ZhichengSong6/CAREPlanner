"""Continuous C2-to-recorded-polyline enclosure using polynomial extrema."""
import argparse
from pathlib import Path
import numpy as np
from scipy.interpolate import PPoly
from round20_protocol import stage
from round18_s0 import current_table
from run_round8_regression import STUDY,load,save

def run(root):
 out=stage(root);_,model=current_table(root);levers=np.array([x['lever_m'] for x in model['links'].values()]);rows=[]
 for i in (1,2,3):
  tag='c629exg014e'+str(i);folder=out/'time'/tag
  with np.load(folder/'bounded_fit.npz') as z:curve=PPoly(z['coefficients'],z['knots'])
  with np.load(folder/'smooth.npz') as z:origin=int(z['ns'][0]);end=int(z['ns'][-1])
  with np.load(root/STUDY/'612_round19/floor'/tag/(tag+'_physical.npz')) as z:
   use=(z['t_ns']>=origin)&(z['t_ns']<=end);t=(z['t_ns'][use]-origin)/1e9;q=z['q'][use]
  maximum=np.zeros(7);witness=None;pieces=0
  for k in range(len(t)-1):
   left,right=t[k:k+2];slope=(q[k+1]-q[k])/(right-left);cuts=np.r_[left,curve.x[(curve.x>left+1e-10)&(curve.x<right-1e-10)],right]
   for a,b in zip(cuts[:-1],cuts[1:]):
    h=b-a;c=np.vstack([curve(a)-(q[k]+(a-left)*slope),curve(a,1)-slope,.5*curve(a,2),curve(a+.5*h,3)/6]);bound=[]
    for j in range(7):
     roots=np.polynomial.polynomial.polyroots([c[1,j],2*c[2,j],3*c[3,j]])
     v=[0.,h]+[float(x.real) for x in roots if abs(x.imag)<1e-9 and 0<x.real<h]
     bound.append(max(abs(np.polynomial.polynomial.polyval(x,c[:,j])) for x in v))
    upper=levers@np.array(bound);pieces+=1
    if upper.max()>maximum.max():witness=dict(interval_s=[float(a),float(b)],link=list(model['links'])[int(upper.argmax())])
    maximum=np.maximum(maximum,upper)
  rows.append(dict(donor=tag,pieces=pieces,continuous_material_deviation_upper_m=float(maximum.max()),per_link_upper_m=maximum.tolist(),witness=witness,within1mm=bool(maximum.max()<=.001),scope='Whole interval of the measured joint-space polyline, including every interior cubic derivative extremum. Global link levers enclose all collision material points; no claim about unrecorded physical motion between measured samples.'))
 save(out/'xr/continuous_polyline_enclosure.json',dict(rows=rows));print([(x['donor'],x['continuous_material_deviation_upper_m']*1000,x['within1mm']) for x in rows],flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
