"""O1/O2/O3 point labels. Offline only; no ROS, mapping, or motion authority."""
import ctypes as ct
import math
from pathlib import Path
import subprocess
import xml.etree.ElementTree as ET
import numpy as np
from runtime_common import F0_SOURCE as WORKTREE, JOINTS, FRAMES, sha, TMP

LO = np.array([-.95, -.95, 0.])
HI = np.array([.95, .95, 1.15])
RES = .05
SHAPE = np.rint((HI-LO)/RES).astype(int)+1
# Retained native/legacy map uses floor on binary64 bounds:38x38x23.
# D2 samples the full declared VisCDF lattice (39x39x24), independently of
# the finite online map; never decode a retained flat cell ID with SHAPE.
MAP_SHAPE = np.floor((HI-LO)/RES).astype(int)+1


def center(points):
    return LO + np.rint((np.asarray(points)-LO)/RES)*RES


def origin(element):
    T = np.eye(4)
    if element is None:
        return T
    x, y, z = np.fromstring(element.get('rpy', '0 0 0'), sep=' ')
    cx, cy, cz = np.cos([x,y,z]); sx, sy, sz = np.sin([x,y,z])
    T[:3,:3] = [[cz*cy, cz*sy*sx-sz*cx, cz*sy*cx+sz*sx],
                [sz*cy, sz*sy*sx+cz*cx, sz*sy*cx-cz*sx],
                [-sy, cy*sx, cy*cx]]
    T[:3,3] = np.fromstring(element.get('xyz', '0 0 0'), sep=' ')
    return T


class Oracle:
    def __init__(self):
        self.urdf = WORKTREE/'src/arm_description/urdf/Arm.urdf'
        self.xml = ET.parse(self.urdf).getroot()
        self.joints = list(self.xml.findall('joint'))
        self.parents = {j.find('child').get('link'):j for j in self.joints}
        self.chains = {}
        byname = {j.get('name'):j for j in self.joints}
        self.limits = np.array([[float(byname[n].find('limit').get(k))
                                for k in ('lower','upper')] for n in JOINTS])
        source = Path(__file__).with_name('a1_mesh.cpp')
        cache=TMP/'oracle_cache';cache.mkdir(parents=True,exist_ok=True)
        binary = cache/('care_a1_'+sha(source)[:20]+'.so')
        if not binary.exists():
            subprocess.run(['c++','-std=c++14','-O3','-shared','-fPIC','-fopenmp',
                            str(source),'-lassimp','-o',str(binary)],check=True)
        self.lib = ct.CDLL(str(binary))
        self.lib.a1_error.restype = ct.c_char_p
        a = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
        b = np.ctypeslib.ndpointer(np.uint8, flags='C_CONTIGUOUS')
        self.lib.a1_load.argtypes = [ct.c_char_p, a]
        self.lib.a1_load.restype = ct.c_void_p
        self.lib.a1_occluded.argtypes = [ct.POINTER(ct.c_void_p),a,a,a,b,ct.c_int,ct.c_int,b]
        self.lib.a1_free.argtypes = [ct.c_void_p]
        self.parts = []
        for link in self.xml.findall('link'):
            for visual in link.findall('visual'):
                mesh = visual.find('geometry/mesh')
                if mesh is None:
                    raise ValueError('Non-mesh visual requires explicit oracle support')
                name = mesh.get('filename')
                prefix = 'package://arm_description/'
                if not name.startswith(prefix):
                    raise ValueError('Unexpected visual package '+name)
                file = WORKTREE/'src/arm_description'/name[len(prefix):]
                scale = np.fromstring(mesh.get('scale','1 1 1'),sep=' ')
                handle = self.lib.a1_load(str(file).encode(),scale)
                if not handle:
                    raise ValueError(self.lib.a1_error().decode())
                self.parts.append((link.get('name'),origin(visual.find('origin')),handle,file))
        self.handles = (ct.c_void_p*len(self.parts))(*(p[2] for p in self.parts))
        optics = {}
        for sensor in self.xml.findall('.//sensor[@type="depth"]'):
            camera = sensor.find('camera');frame = sensor.findtext('plugin/frameName')
            if frame not in FRAMES:
                continue
            width,height = [int(camera.findtext('image/'+k)) for k in ('width','height')]
            hfov = float(camera.findtext('horizontal_fov'))
            # Gazebo square pixels, exact vertical focal convention.
            optics[frame] = (hfov,2*math.atan(height/width*math.tan(hfov/2)),width,height)
        if set(optics)!=set(FRAMES) or len(set(optics.values()))!=1:
            raise ValueError('Sensor identity or optics differ')
        self.hfov,self.vfov,self.width,self.height = optics[FRAMES[0]]

    def chain(self, link):
        if link not in self.chains:
            todo=[];current=link
            while current!='base_link':
                joint=self.parents[current];todo.append(joint)
                current=joint.find('parent').get('link')
            self.chains[link]=todo[::-1]
        return self.chains[link]

    def transforms(self, q):
        q=np.atleast_2d(np.asarray(q,float));memo={'base_link':np.broadcast_to(np.eye(4),(len(q),4,4)).copy()}
        def get(link):
            if link in memo:return memo[link]
            j=self.parents[link];T=get(j.find('parent').get('link'))@origin(j.find('origin'))
            if j.get('type')!='fixed':
                if j.get('type') not in ('revolute','continuous'):raise ValueError(j.get('type'))
                axis=np.fromstring(j.find('axis').get('xyz'),sep=' ');axis/=np.linalg.norm(axis)
                x,y,z=axis;K=np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
                angle=q[:,JOINTS.index(j.get('name'))];c=np.cos(angle)[:,None,None];s=np.sin(angle)[:,None,None]
                motion=np.broadcast_to(np.eye(4),(len(q),4,4)).copy()
                motion[:,:3,:3]=c*np.eye(3)+(1-c)*np.outer(axis,axis)+s*K
                T=T@motion
            memo[link]=T;return T
        for link in set(FRAMES)|{p[0] for p in self.parts}:get(link)
        return memo

    def frames(self,q):
        poses=self.transforms(q)
        heads=np.stack([poses[s] for s in FRAMES],axis=1)
        body=np.stack([poses[l]@off for l,off,_,_ in self.parts],axis=1)
        return heads,body

    def labels(self,q,p):
        p=np.asarray(p,float);heads,body=self.frames(q)
        local=np.einsum('nsji,nsj->nsi',heads[:,:,:3,:3],p[:,None]-heads[:,:,:3,3])
        x,y,z=np.moveaxis(local,-1,0)
        def inside(h,v,near,far):
            return ((abs(x)<=z*np.tan(h/2))&(abs(y)<=z*np.tan(v/2))&(z>=near)&(z<=far))
        o1=inside(math.radians(50),math.radians(66),.2,.7)
        frustum=inside(self.hfov,self.vfov,.02,.75)
        blocked=np.zeros(frustum.shape,np.uint8)
        self.lib.a1_occluded(self.handles,np.ascontiguousarray(body),np.ascontiguousarray(heads),
                            np.ascontiguousarray(p),np.ascontiguousarray(frustum,np.uint8),len(p),len(self.parts),blocked)
        o2=frustum&~blocked.astype(bool)
        start_z=heads[:,:,2,3];delta_z=p[:,None,2]-start_z
        ratio=np.divide(-start_z,delta_z,out=np.full_like(delta_z,np.inf),where=abs(delta_z)>1e-15)
        # Infinite ground plane, as in the empty Gazebo scene; clip in optical z.
        ground=(ratio>np.divide(.02,z,out=np.full_like(z,np.inf),where=z>0))&(ratio<1.-1e-9)
        o3=o2&~ground
        edge=np.minimum(self.hfov/2-np.arctan2(abs(x),z),self.vfov/2-np.arctan2(abs(y),z))*180/math.pi
        return dict(O1=o1,O2=o2,O3=o3,frustum=frustum,self_blocked=blocked.astype(bool),
                    scene_blocked=ground,z=z,edge_deg=edge)

    def receipt(self):
        return dict(urdf_sha256=sha(self.urdf),meshes=[dict(link=l,file=str(f),sha256=sha(f)) for l,_,_,f in self.parts],
                    actual_hfov_deg=math.degrees(self.hfov),actual_vfov_deg=math.degrees(self.vfov),
                    width=self.width,height=self.height,near_m=.02,far_m=.75,
                    render_clip_override='G1 .02 m (frozen XML clip is overridden, matching XG)',
                    O1='50/66 deg, optical depth .2-.7 m, no occlusion; exact user definition, no 10mm training erosion',
                    O2='Actual camera optics + front-face visual triangle occlusion, optical clip .02-.75 m',
                    O3='O2 plus empty-scene infinite ground plane',
                    O4='Reserved for actual recorded FREE writes; never inferred from O1/O2/O3',
                    ray_implementation_sha256=sha(Path(__file__).with_name('a1_mesh.cpp')))
