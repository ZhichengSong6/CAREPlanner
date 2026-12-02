"""Reuse exact ray-to-cell dependencies across single-prior-cell deletions."""
import ctypes as ct
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import threading
import numpy as np
from round17_closure import CachedClosure
from round14_bootstrap import WORDS
from audit_mount_envelope import replay


class SymbolicClosure(CachedClosure):
    def __init__(self,root):
        super().__init__(root)
        source=Path(__file__).with_name('round17_guard_groups.cpp')
        material=b''.join(source.with_name(p).read_bytes() for p in
            ('round17_guard_groups.cpp','round14_geometry.cpp','oracle_clearance.cpp','oracle_raster.cpp'))
        identity=hashlib.sha256(material).hexdigest()
        lib=Path(tempfile.gettempdir())/('care_r17_groups_'+identity[:20]+'.so')
        if not lib.exists():
            flags=shlex.split(subprocess.check_output(['pkg-config','--cflags','--libs','fcl'],text=True))
            subprocess.run(['c++','-std=c++14','-O3','-shared','-fPIC','-fopenmp',str(source),'-o',str(lib),*flags],check=True)
        self.groups=ct.CDLL(str(lib))
        d=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
        b=np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS');u=np.ctypeslib.ndpointer(np.uint64,flags='C_CONTIGUOUS')
        self.groups.guard_groups.argtypes=[d,d,i,d,ct.c_int,d,ct.c_int,d,b,i,ct.c_int,u,u,i,i]
        self.symbolic=self.out/('symbolic_'+identity[:20]);self.symbolic.mkdir(exist_ok=True)
        self.symbolic_memory={}

    def static_data(self,q):
        key=hashlib.sha256(np.asarray(q,dtype=np.float64).tobytes()).hexdigest()
        with self.lock:data=self.symbolic_memory.get(key)
        if data is None:
            file=self.symbolic/(key+'.npz')
            if file.exists():
                with np.load(file) as z:data=tuple(z[k] for k in ('near','free','occupied','guards','counts'))
            else:
                visual,heads=self.opt.frames(q);body=self.body(q)[0]
                ray=np.column_stack((self.opt.pixels,np.ones(len(self.opt.pixels))))
                ray*=.02/np.linalg.norm(ray,axis=1)[:,None]
                points=np.concatenate([h[:3,3]+ray@h[:3,:3].T for h in heads[0]])
                near=np.ascontiguousarray(np.unique(replay.indices(points.astype(np.float32).astype(float))),dtype=np.int32)
                free=np.zeros((len(near)+1,WORDS),np.uint64);occupied=np.zeros(WORDS,np.uint64)
                guards=np.zeros(len(near),np.int32);counts=np.zeros(3,np.int32)
                for head in heads[0]:
                    depths,_,classes=self.opt.rays(visual[0],head)
                    R=body[:,:3,:3].transpose(0,2,1);local=np.empty((len(body),3,4))
                    local[:,:,:3]=R@head[:3,:3];local[:,:,3]=(R@(head[:3,3]-body[:,:3,3])[:,:,None])[:,:,0]
                    self.groups.guard_groups(np.ascontiguousarray(head[:3]),np.ascontiguousarray(local),self.kinds,
                        self.sizes,len(body),self.opt.pixels,len(depths),depths,classes,near,len(near),free,occupied,guards,counts)
                data=near,free,occupied,guards,counts
                temporary=file.with_name(file.stem+'.tmp-%d-%d.npz'%(os.getpid(),threading.get_ident()))
                np.savez_compressed(temporary,**dict(zip(('near','free','occupied','guards','counts'),data)))
                os.replace(temporary,file)
            with self.lock:
                self.symbolic_memory[key]=data
                if len(self.symbolic_memory)>16384:self.symbolic_memory.pop(next(iter(self.symbolic_memory)))
        return data

    def observe(self,q,known):
        data=self.static_data(q)
        near,free,occupied,guards,counts=data;accept=np.asarray(known)[near]==1
        enabled=np.r_[True,accept]
        bits=np.bitwise_or.reduce(free[enabled],axis=0)
        occupied=np.unpackbits(occupied.view(np.uint8),bitorder='little')[:replay.N].astype(bool)
        available=np.unpackbits(bits.view(np.uint8),bitorder='little')[:replay.N].astype(bool)
        current=counts.copy();current[1]+=int(guards[~accept].sum())
        return available&~occupied&~self.mask,occupied,current
