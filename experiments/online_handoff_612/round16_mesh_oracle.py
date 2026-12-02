"""Offline donor optics against actual STL visuals; no replacement by collision primitives."""
import ctypes as ct,hashlib,subprocess,tempfile,xml.etree.ElementTree as ET,shlex
from pathlib import Path
import numpy as np
from compute_fixed_mount_mask import RobotGeometry,distance
from oracle_ray_model import DepthOracle,FRAMES,pose,world_parts,load_native
from audit_mount_envelope import replay
from round15_ray_self import kinematic_frames

def native():
 source=Path(__file__).with_name('round16_mesh_rays.cpp');key=hashlib.sha256(source.read_bytes()).hexdigest()[:16]
 target=Path(tempfile.gettempdir())/('care_round16_mesh_'+key+'.so')
 if not target.exists():
  flags=shlex.split(subprocess.check_output(['pkg-config','--cflags','--libs','fcl'],text=True))
  subprocess.run(['c++','-O3','-std=c++14','-shared','-fPIC',str(source),'-lassimp','-o',str(target)]+flags,check=True)
 lib=ct.CDLL(str(target));d=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
 lib.mesh_load.argtypes=[ct.c_char_p,d];lib.mesh_load.restype=ct.c_void_p
 lib.mesh_error.restype=ct.c_char_p;lib.mesh_free.argtypes=[ct.c_void_p]
 lib.mesh_cast.argtypes=[ct.c_void_p,d,d,ct.c_int,ct.c_double,ct.c_double,d]
 lib.mesh_distance.argtypes=[ct.c_void_p,d,ct.c_void_p,d];lib.mesh_distance.restype=ct.c_double
 lib.mesh_self.argtypes=[ct.POINTER(ct.c_void_p),d,ct.c_int,ct.c_int,np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS'),np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')]
 return lib

class MeshOracle(DepthOracle):
 def __init__(self,robot_file,collision_file,world_file,stride,mesh_package_root=None):
  filter_geometry=RobotGeometry(collision_file);self.robot=kinematic_frames(robot_file);root=ET.parse(robot_file).getroot();self.meshlib=native();self.parts=[]
  package=Path(mesh_package_root) if mesh_package_root is not None else Path(robot_file).parent.parent
  for link in root.findall('link'):
   for visual in link.findall('visual'):
    mesh=visual.find('geometry/mesh')
    if mesh is None:raise ValueError('Donor mesh oracle requires explicit support for non-mesh visual')
    filename=mesh.get('filename');prefix='package://arm_description/'
    if not filename.startswith(prefix):raise ValueError('Unregistered visual package: '+filename)
    path=package/filename[len(prefix):];scale=np.array([float(x) for x in mesh.get('scale','1 1 1').split()])
    handle=self.meshlib.mesh_load(str(path).encode(),scale)
    if not handle:raise ValueError('Visual load failed: '+self.meshlib.mesh_error().decode())
    origin=visual.find('origin');xyz,rpy=([float(v) for v in (origin.get(k,'0 0 0') if origin is not None else '0 0 0').split()] for k in ('xyz','rpy'))
    self.parts.append((link.get('name'),pose(xyz,rpy),handle,str(path)))
  self.links=[p[0] for p in self.parts];self.offset=np.array([p[1] for p in self.parts]);self.nbody=len(self.parts)
  external=world_parts(world_file);self.env=np.array([p[3] for p in external]);self.envkinds=np.array([p[1] for p in external],np.int32);self.envsizes=np.array([p[2] for p in external],float)
  optics={}
  for sensor in root.findall('.//sensor[@type="depth"]'):
   camera=sensor.find('camera');plugin=sensor.find('plugin');frame=plugin.findtext('frameName')
   if frame not in FRAMES:continue
   values=tuple(float(camera.findtext('clip/'+key)) for key in ('near','far'))
   if values!=tuple(float(plugin.findtext(key)) for key in ('pointCloudCutoff','pointCloudCutoffMax')):raise ValueError('Clip and plugin cutoffs differ')
   optics[frame]=(int(camera.findtext('image/width')),int(camera.findtext('image/height')),float(camera.findtext('horizontal_fov')),*values)
  if set(optics)!=set(FRAMES) or len(set(optics.values()))!=1:raise ValueError('Donor cameras differ')
  width,height,hfov,self.near,self.far=optics[FRAMES[0]];f=width/(2*np.tan(hfov/2))
  u,v=np.meshgrid(np.arange(0,width,stride),np.arange(0,height,stride));self.uv=np.column_stack((u.ravel(),v.ravel()))
  self.pixels=np.ascontiguousarray((self.uv-[(width-1)/2,(height-1)/2])/f)
  self.optics=dict(width=width,height=height,stride=stride,hfov_rad=hfov,near_m=self.near,far_m=self.far,rays_per_head=len(self.uv),
    model='actual donor STL visuals with front-face culling; native primitive self filter; requires recorded-packet equivalence before closure conclusions')
  self.lib=load_native();self.dims=np.array(replay.SHAPE,np.int32);self.names=[p[3] for p in self.parts]+[p[4] for p in external]
  self.filter_parts=[(p['link'],p) for p in filter_geometry.primitives]
  self.body_index={link:self.links.index(link) for link,_ in self.filter_parts}
  def owner(link):
   depth=0
   while link in self.robot.parents:
    joint=self.robot.parents[link];depth+=joint.type!='fixed';link=joint.parent
   return depth
  self.owners=np.array([owner(link) for link in self.links],np.int32)
  self.handles=(ct.c_void_p*len(self.parts))(*(p[2] for p in self.parts))

 def frames(self,q):
  transforms=self.robot.poses(list(set(self.links)|set(FRAMES)|set(p[0] for p in self.filter_parts)),q)
  body=np.stack([transforms[p] for p in self.links],axis=1)@self.offset
  return body,np.stack([transforms[p] for p in FRAMES],axis=1)

 def self_clear(self,q):
  body,_=self.frames(q);valid=np.empty(len(body),np.uint8)
  self.meshlib.mesh_self(self.handles,np.ascontiguousarray(body),len(body),len(self.parts),self.owners,valid)
  return valid.astype(bool)

 def rays(self,body,head,pixels=None):
  # P2 calls one measured configuration at a time; filter frames use that same pose.
  pixels=self.pixels if pixels is None else np.ascontiguousarray(pixels)
  n=len(pixels);depth=np.full(n,np.inf);obj=np.full(n,-1,np.int32);hit=np.zeros(n,np.uint8)
  for i,(part,(_,_,handle,_)) in enumerate(zip(body,self.parts)):
   R=part[:3,:3].T;T=np.ascontiguousarray(np.column_stack((R@head[:3,:3],R@(head[:3,3]-part[:3,3]))))
   d=np.empty(n);self.meshlib.mesh_cast(handle,T,pixels,n,self.near,self.far,d)
   take=d<depth;depth[take]=d[take];obj[take]=i
  R=np.swapaxes(self.env[:,:3,:3],1,2);T=np.empty((len(self.env),3,4));T[:,:,:3]=R@head[:3,:3];T[:,:,3]=(R@(head[:3,3]-self.env[:,:3,3])[:,:,None])[:,:,0]
  d=np.empty(n);objects=np.empty(n,np.int32);h=np.empty(n,np.uint8)
  self.lib.oracle_rays(T,self.envkinds,self.envsizes,0,len(self.env),pixels,n,self.near,self.far,d,objects,h)
  take=d<depth;depth[take]=d[take];obj[take]=objects[take]+self.nbody
  valid=np.isfinite(depth);hit[valid]=1
  xyz=head[:3,3]+(np.column_stack((pixels,np.ones(n)))[valid]*depth[valid,None])@head[:3,:3].T
  close=np.zeros(len(xyz),bool)
  for link,p in self.filter_parts:
   index=self.body_index[link];transform=body[index]@np.linalg.inv(self.offset[index])@p['origin'];close|=distance(p,(xyz-transform[:3,3])@transform[:3,:3])<=.001
  ids=np.flatnonzero(valid);hit[ids[close]]=2
  return depth,obj,hit
