"""Sampled closures only after all actual-mesh trajectory positive controls pass."""
import argparse,ctypes as ct,hashlib,os,subprocess,tempfile,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np
from round14_bootstrap import Model,WORDS,pool,run,kernel
from round16_mesh_oracle import MeshOracle
from round16_evidence import X,output,runtime,metric
from round16_p2_replay import resample
from oracle_path import LINKS
from oracle_ray_model import urdf_parts
from compute_fixed_mount_mask import RobotGeometry
from brake_start_trials import kinematics
from audit_mount_envelope import replay
from run_round8_regression import STUDY,load,save
from round14_prior_inputs import TAGS

class Closure(Model):
 def __init__(self,root,configuration):
  self.root=root;self.out=output(root)/'p2/closure'/configuration;self.out.mkdir(parents=True,exist_ok=True)
  rt=runtime(root,X[0]);robot=rt/'src/arm_description/urdf';render=robot/'Arm.urdf'
  if configuration=='G1':
   tree=ET.parse(render)
   for sensor in tree.findall('.//sensor[@type="depth"]'):
    sensor.find('camera/clip/near').text='0.02';sensor.find('plugin/pointCloudCutoff').text='0.02'
   render=self.out/'render_002.urdf';tree.write(render)
  self.opt=MeshOracle(render,robot/'Arm_with_self_filter_collision.urdf',rt/'src/arm_description/worlds/maixsense_empty.world',8,mesh_package_root=robot.parent)
  self.geom=RobotGeometry(robot/'Arm_with_self_filter_collision.urdf');parts=urdf_parts(ET.parse(self.geom.path).getroot(),'collision')
  self.body_links=[p[0] for p in parts];self.offset=np.array([p[3] for p in parts]);self.kinds=np.array([p[1] for p in parts],np.int32);self.sizes=np.array([p[2] for p in parts],float)
  self.owners=np.array([LINKS.index(p[0]) for p in parts],np.int32)
  self.opt.robot.geometry_by_link=self.geom.geometry_by_link;self.opt.robot.primitives=self.geom.primitives
  table=load(Path(load(root/STUDY/'612_round10/j1/i3a/deployment.json')['approved_unified_file']))
  self.r=np.array([0.]+[table['links'][l]['r_m'][0] for l in LINKS[1:]])
  self.lever=np.array([kinematics(self.geom)[1][l] for l in LINKS[1:]])
  self.lib,self.kernel_sha256=kernel();a=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS');b=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')
  self.lib.closure_guarded_map.argtypes=[a,a,i,a,ct.c_int,a,ct.c_int,a,b,b,b,b,i]
  source=Path(__file__).with_name('round16_requirements.cpp');key=hashlib.sha256(source.read_bytes()).hexdigest()[:16];dest=Path(tempfile.gettempdir())/('care_requirements_'+key+'.so')
  if not dest.exists():subprocess.run(['c++','-O3','-std=c++14','-shared','-fPIC','-fopenmp','-I/usr/include/eigen3',str(source),'-o',str(dest)],check=True)
  self.req=ct.CDLL(str(dest));u=np.ctypeslib.ndpointer(np.uint64,flags='C_CONTIGUOUS');self.req.requirements.argtypes=[a,ct.c_int,i,a,i,ct.c_int,a,u,u,b]
  priors=np.load(root/STUDY/'612_round14/p1'/TAGS[0]/'native_priors.npz');self.q0=priors['q0'];self.small=priors['small'];self.large=priors['large'];self.retain_evidenced_mount=True
  self.mask=np.zeros(replay.N,bool)
  for v in load(root/STUDY/'612_round2/fixed_mount_voxels.json')['voxels']:self.mask[np.ravel_multi_index(tuple(v['index']),replay.SHAPE)]=True
  witness=[self.q0]
  for tag in X:
   _,folder=metric(root,tag);p=np.load(folder/(tag+'_physical.npz'));t,q=resample(p['t_ns'],p['q'],self.lever);witness.extend(q)
  self.witness=np.array(witness);self.goal_q=self.witness[-1];self.goal_T=self.opt.robot.poses(['EE_link'],self.goal_q)['EE_link'][0]
  self.configuration=configuration

 def body(self,q):
  poses=self.geom.poses(list(set(self.body_links)),q);return np.stack([poses[p] for p in self.body_links],axis=1)@self.offset

 def requirements(self,q):
  q=np.atleast_2d(q);body=self.body(q);hard=np.zeros((len(q),WORDS),np.uint64);reserve=np.zeros_like(hard);valid=np.empty(len(q),np.uint8)
  self.req.requirements(np.ascontiguousarray(body),len(q),self.kinds,self.sizes,self.owners,len(self.kinds),self.r,hard,reserve,valid)
  valid[~self.opt.self_clear(q)]=0
  return hard,reserve,valid

 def observe(self,q,known):
  visual,heads=self.opt.frames(q);body=self.body(q)[0];state=np.zeros(replay.N,np.uint8);no=state.copy();counts=np.zeros(3,np.int32)
  for head in heads[0]:
   rays=self.opt.rays(visual[0],head)
   if self.configuration=='XF1n':
    image,_,_=self.opt.map_rays(head,rays,no_return=no);np.maximum(state,image,out=state)
   else:
    depth,_,classes=rays;R=body[:,:3,:3].transpose(0,2,1);local=np.empty((len(body),3,4));local[:,:,:3]=R@head[:3,:3];local[:,:,3]=(R@(head[:3,3]-body[:,:3,3])[:,:,None])[:,:,0]
    self.lib.closure_guarded_map(np.ascontiguousarray(head[:3]),np.ascontiguousarray(local),self.kinds,self.sizes,len(body),self.opt.pixels,len(depth),depth,classes,np.ascontiguousarray(known),state,no,counts)
  occupied=state==2;free=((state==1)|(no!=0))&~occupied&~self.mask
  return free,occupied,counts

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--configuration',choices=['XF1n','G1'],required=True);p.add_argument('--variant',default='P1227');p.add_argument('--mode',choices=['h','r0'],default='h');a=p.parse_args()
 if os.getenv('CARE_P2_DONOR_REPLAY')!='true':raise RuntimeError('Offline P2 flag defaults off')
 positive=load(output(a.workspace)/'p2/replay_summary.json')
 if not positive['passed']:raise RuntimeError('P2 positive replay failed; closures stopped')
 model=Closure(a.workspace,a.configuration);variants=model.variants();samples=pool(model)
 result=run(model,samples,a.variant,variants[a.variant],a.mode)
 result.update(sensor_configuration=a.configuration,mask_rule='Complete prior retained, sensor rays never add mask cells',positive_replay='3/3 actual donor meshes; no proxy self-collision substitution',
    sampled_negative_is_impossibility_proof=False)
 save(model.out/(a.variant+'_'+a.mode)/'result.json',result)
