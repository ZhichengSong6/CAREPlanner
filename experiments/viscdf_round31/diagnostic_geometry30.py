"""Offline representation checks. No ROS, simulation or planning-node startup."""
import ctypes as ct,contextlib,importlib.util,io,sys
import numpy as np
from common30 import *
FROZEN=ROOT/'.runtime_tmp/viscdf_round25/AVX_final/tree'
def load_file(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
class Geometry:
    def __init__(self):
        sys.path.extend([str(WORKTREE/'experiments/viscdf_round24'),str(WORKTREE/'experiments/viscdf_round23')])
        module=load_file('_r30_original_geometry',WORKTREE/'experiments/viscdf_round24/generate_scenes.py')
        module.TMP=TMP/'D1/mesh';module.TMP.mkdir(parents=True,exist_ok=True)
        with contextlib.redirect_stdout(io.StringIO()):self.mesh=module.Geometry()
        self.lib=ct.CDLL(str(TMP/'D1/d1_geometry.so'));a=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');f=np.ctypeslib.ndpointer(np.float32,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
        self.lib.d1_error.restype=ct.c_char_p;self.lib.d1_init.argtypes=[ct.c_char_p,ct.c_char_p]
        urdf=FROZEN/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf'
        self.primitive_count=self.lib.d1_init(str(urdf).encode(),str(urdf).encode())
        if self.primitive_count!=21:raise RuntimeError(self.lib.d1_error())
        self.lib.d1_centers.argtypes=[a,a,ct.c_int,f,i];self.lib.d1_displacement.argtypes=[a];self.lib.d1_displacement.restype=ct.c_double
        sys.path.insert(0,str(FROZEN/'src/care_collision_cdf/scripts'))
        from collision_cdf_model import CollisionCDF
        import torch
        torch.set_num_threads(2);self.torch=torch
        checkpoint=ROOT/'.runtime_tmp/c639g06023e1/baseline/fixed/runtime/src/care_collision_cdf/checkpoints/cdf_25mm_v2/model.pt'
        assert sha(checkpoint)=='d153c5b08af0d2b8ce12da500fe13d5d0b04cfc0d9ce07a2e6ad4d2dfd93a4e6'
        self.cdf=CollisionCDF(str(checkpoint),device='cpu',checkpoint_key='5000',activation='relu')
        self.mask={tuple(v)for v in json.loads((STUDY/'612_round11/b/phase_e_fixed_mount_voxels.json').read_text())['voxels']}
    def cells(self,boxes,ground=True):
        idx=np.indices((38,38,23)).reshape(3,-1).T;xyz=np.array([-.95,-.95,0.])+.05*idx
        occupied=(idx[:,2]==0)if ground else np.zeros(len(idx),bool)
        for b in boxes:
            b=np.asarray(b);occupied|=np.all((xyz+.025>=b[:3]-b[3:]/2-1e-12)&(xyz-.025<=b[:3]+b[3:]/2+1e-12),axis=1)
        occupied&=np.array([tuple(t)not in self.mask for t in idx]);return idx[occupied],np.ascontiguousarray(xyz[occupied])
    def gcdf(self,q,xyz):
        q=np.ascontiguousarray(q,float);raw=np.empty(len(xyz),np.float32);owner=np.empty(len(xyz),np.int32)
        if self.lib.d1_centers(q,xyz,len(xyz),raw,owner):raise RuntimeError(self.lib.d1_error())
        minimum=float(raw.min())-.05*np.sqrt(3)/2 if len(raw)else 1e6
        selected=np.flatnonzero(raw<=.075);selected=selected[np.argsort(raw[selected],kind='stable')[:250]]
        learned=None
        if len(selected):
            x=np.c_[xyz[selected].astype(np.float32),np.broadcast_to(q.astype(np.float32),(len(selected),7))]
            with self.torch.inference_mode():v=self.cdf.model(self.torch.from_numpy(x)).numpy().ravel()
            learned=float(v.min())
        witness=None if not len(raw)else dict(cell_xyz_m=xyz[int(raw.argmin())].tolist(),primitive_index=int(owner[int(raw.argmin())]),center_clearance_m=float(raw.min()))
        return dict(occupied_volume_clearance_m=minimum,learned_min=learned,selected_pairs=len(selected),accepted=minimum>=0 and(learned is None or learned>=.01),learned_safety_margin_model_units=.01,learned_signed_margin=None if learned is None else learned-.01,witness=witness)
    def mesh_clearance(self,q,boxes):
        """Exact FCL on moving collision meshes; fixed mounting base exempt."""
        m=self.mesh;indices=np.flatnonzero(m.owners>0);handles=(ct.c_void_p*len(indices))(*(m.parts[j][2]for j in indices));body=np.ascontiguousarray(m.body(q)[indices]);owners=np.ascontiguousarray(m.owners[indices]);b=np.ascontiguousarray(boxes,float).reshape(-1,6)
        out=np.empty(len(indices)*len(b));count=m.lib.scene_constraints(handles,body,len(indices),owners,b,len(b),1|8,out)
        if count!=len(out):raise RuntimeError('FCL shape mismatch')
        internal=m.constraint_values(np.asarray(q,float),np.empty((0,6)))
        return dict(environment_m=float(out.min())if len(out)else None,self_m=float(internal[:len(m.pairs)].min()),ground_m=float(internal[len(m.pairs):].min()))
def merged_cubes(idx):
    """Exact union as x-runs, merging identical xy runs vertically."""
    groups={}
    for z in sorted(set(idx[:,2])):
        plane=idx[idx[:,2]==z]
        for y in sorted(set(plane[:,1])):
            xs=sorted(plane[plane[:,1]==y,0]);runs=[]
            for x in xs:
                if runs and x==runs[-1][1]+1:runs[-1][1]=int(x)
                else:runs.append([int(x),int(x)])
            for lo,hi in runs:groups.setdefault((int(z),lo,hi),[]).append(int(y))
    boxes=[]
    for(z,lo,hi),ys in groups.items():
        runs=[]
        for y in ys:
            if runs and y==runs[-1][1]+1:runs[-1][1]=y
            else:runs.append([y,y])
        for ya,yb in runs:boxes.append([-.95+.05*(lo+hi)/2,-.95+.05*(ya+yb)/2,.05*z,.05*(hi-lo+1),.05*(yb-ya+1),.05])
    return np.asarray(boxes,float).reshape(-1,6)
