"""Convert the prepared analytic law to exact native quadratic interpolation."""
import argparse
from pathlib import Path
import numpy as np
from scipy.interpolate import PPoly
from round20_protocol import W,stage
from round20_retime import sample
from round18_s0 import current_table
from run_round8_regression import STUDY,load,save,digest
from score_hard_floor import nearest_unknown
from brake_start_envelope import geometry
from brake_start_trials import MODEL
from round18_time import inverse

def run(root,repeat):
 out=stage(root)/'xr/paths'/str(repeat);file=out/'reference.npz'
 with np.load(file) as z:r={k:z[k] for k in z.files}
 curve=PPoly(r['coefficients'],r['knots']);t=np.unique(np.round(r['t'],10));t[-1]=r['t'][-1]
 analytic,v,a,phase=sample(curve,r['path_s'],r['path_speed'],r['path_t'],t)
 q=np.vstack([analytic[0],analytic[0]+np.cumsum(.5*(v[:-1]+v[1:])*np.diff(t)[:,None],axis=0)])
 _,old=current_table(root);levers=np.array([old['links'][l]['lever_m'] for l in old['links']]);err=float(np.max(abs(q-analytic)@levers.T))
 mid=.5*(t[:-1]+t[1:]);truth,*_=sample(curve,r['path_s'],r['path_speed'],r['path_t'],mid)
 actual=q[:-1]+.5*np.diff(t)[:,None]*v[:-1]+.125*np.diff(t)[:,None]*(v[1:]-v[:-1])
 err=max(err,float(np.max(abs(truth-actual)@levers.T)))
 acceleration=abs(np.diff(v,axis=0)/np.diff(t)[:,None]).max()
 receipt=load(out/'eligibility.json')
 if err+receipt['C2_sampled_material_deviation_m']>.001 or acceleration>.5+1e-8:raise ValueError('Native curve geometry/acceleration bound')
 tag='c629exg014e'+str(repeat)
 with np.load(stage(root)/'time'/tag/'smooth.npz') as z:start_ns=z['ns'][0]
 with np.load(root/STUDY/'612_round19/cache'/(tag+'_grids.npz')) as z:maps={k:z[k] for k in z.files}
 ix=np.searchsorted(maps['stamps'],start_ns+np.rint(phase*1e9).astype(np.int64),'right')-1
 geom,_=geometry(W/MODEL);d,c=nearest_unknown(geom,list(old['links']),q,maps['states'],ix)
 allowed=np.array([[inverse(old,l,float(dd))[0] for l,dd in zip(old['links'],row)] for row in d])
 proxy=abs(v)@levers.T;violations=np.argwhere(proxy>allowed+1e-8)
 r.update(t=t,q=q,dq=v,ddq=a,analytic_q=analytic,phase=phase)
 np.savez_compressed(file,**r)
 receipt.update(native_quadratic_material_error_m=err,native_quadratic_max_acceleration_rad_s2=float(acceleration),reference_sha256=digest(file),native_margin_violations=len(violations))
 if len(violations):
  i,j=violations[0];receipt.update(eligible=False,reason='Native quadratic donor-map speed margin discrepancy',witness=dict(time_s=float(t[i]),link=list(old['links'])[j],d_m=float(d[i,j]),proxy=float(proxy[i,j]),allowed=float(allowed[i,j])))
 save(out/'eligibility.json',receipt);print(repeat,'native-error mm',err*1000,'accel',acceleration,'margin violations',len(violations),flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);p.add_argument('--repeat',type=int,required=True);a=p.parse_args();run(a.workspace,a.repeat)
