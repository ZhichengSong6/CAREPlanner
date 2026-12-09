"""Describe already frozen speed inputs; no extra inference/rays or timing."""
import ast,math,types,xml.etree.ElementTree as ET
import numpy as np
from round26_common import *

def describe(pkg):
    from runtime_common import FRAMES
    source=pkg.source(WORKTREE/'experiments/viscdf_round31/a1_oracle.py');tree=ast.parse(source.read_text())
    origin=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='origin')
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='Oracle')
    transform=next(n for n in cls.body if isinstance(n,ast.FunctionDef)and n.name=='transforms')
    scope=dict(np=np,JOINTS=JOINTS,FRAMES=FRAMES)
    exec(compile(ast.Module(body=[origin,transform],type_ignores=[]),str(source),'exec'),scope)
    data=pkg.source(OUT/'SPD/inputs.npz')
    with np.load(data)as z:q=z['q'].copy();p=z['p'].copy()
    urdf=pkg.source(FROZEN_AVX/'src/arm_description/urdf/Arm.urdf');xml=ET.parse(urdf).getroot()
    robot=types.SimpleNamespace(parts=[],parents={j.find('child').get('link'):j for j in xml.findall('joint')})
    transforms=scope['transforms'](robot,q);heads=np.stack([transforms[s]for s in FRAMES],axis=1)
    camera=next(s.find('camera')for s in xml.findall('.//sensor[@type="depth"]')if s.findtext('plugin/frameName')in FRAMES)
    width,height=[int(camera.findtext('image/'+k))for k in('width','height')];hfov=float(camera.findtext('horizontal_fov'))
    vfov=2*math.atan(height/width*math.tan(hfov/2))
    local=np.einsum('nsji,nsj->nsi',heads[:,:,:3,:3],p[:,None]-heads[:,:,:3,3]);x,y,z=np.moveaxis(local,-1,0)
    frustum=(abs(x)<=z*np.tan(hfov/2))&(abs(y)<=z*np.tan(vfov/2))&(z>=.02)&(z<=.75)
    return dict(pairs=len(p),in_any_actual_frustum=int(frustum.any(axis=1).sum()),
        outside_all_frusta_fraction=float((~frustum.any(axis=1)).mean()),hfov_deg=math.degrees(hfov),vfov_deg=math.degrees(vfov),
        near_m=.02,far_m=.75,target_sampling='Seeded uniformUNKNOWN centers, actual saved1ms q and causal preceding map; not the D3 planner-issued target distribution',
        descriptive_only=True,no_new_timing_or_ray_or_model_call=True,
        consequence='O3 has an exact all-frusta-negative fast path. Single-query forward costs do not establish gradient-search or complete selection-decision costs.')
