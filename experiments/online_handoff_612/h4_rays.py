"""Round-eight isolated native and counterfactual mapping of the same finite rays."""

import ctypes as ct
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from audit_mount_envelope import replay
from oracle_ray_model import digest

VARIANTS = dict(native25=.025, exact_dda=0., step10=.010)


@lru_cache(1)
def tracer():
    src = Path(__file__).with_name('h4_ray_traversal.cpp')
    lib = Path(tempfile.gettempdir()) / ('care_h4_' + str(os.getuid()) + '_' + digest(src.read_bytes())[:20] + '.so')
    if not lib.is_file():
        fd, temp = tempfile.mkstemp(suffix='.so', dir=lib.parent)
        os.close(fd)
        try:
            subprocess.run(['c++', '-std=c++14', '-O3', '-fPIC', '-shared', str(src), '-o', temp], check=True)
            os.replace(temp, lib)
        finally:
            if os.path.exists(temp):
                os.unlink(temp)
    f = ct.CDLL(str(lib)).trace_segments
    d = np.ctypeslib.ndpointer(np.float64, flags='C_CONTIGUOUS')
    b = np.ctypeslib.ndpointer(np.uint8, flags='C_CONTIGUOUS')
    ix = np.ctypeslib.ndpointer(np.int32, flags='C_CONTIGUOUS')
    f.argtypes = [d,d,b,ct.c_int,d,ix,ct.c_double,ct.c_double,ct.c_double,ct.c_double,
                  ct.c_double,ct.c_int,b,b,d]
    f.restype = None
    return f


def trace(a, b, occupied, mode, target=-1, grid=None):
    a, b = (np.ascontiguousarray(x, dtype=np.float64).reshape(-1,3) for x in (a,b))
    occupied = np.ascontiguousarray(occupied, dtype=np.uint8)
    if len(a) != len(b) or len(a) != len(occupied) or occupied.ndim != 1:
        raise ValueError('The three finite-return packet arrays must have matching rows')
    if grid is None:
        grid = np.zeros(replay.N, np.uint8)
    flags = np.zeros(len(a), np.uint8)
    distance = np.full(len(a), -1., dtype=float)
    tracer()(a,b,occupied,len(a),replay.LO,np.array(replay.SHAPE,np.int32),replay.RES,
             .025,.05,1.5,VARIANTS[mode],int(target),grid,flags,distance)
    return grid, flags, distance


def adapt(head, pixels, rays, near=.15, far=.75):
    """Use the two native float32 wire conversions and the self-clipping policy."""
    depths, objects, kind = rays
    finite = np.flatnonzero((kind>0) & np.isfinite(depths))
    if not len(finite):
        return finite, np.empty((0,3)), np.empty((0,3)), np.empty(0, np.uint8)
    camera = head[:3,3]
    origin = camera.astype(np.float32).astype(float)
    local = (np.column_stack((pixels[finite], np.ones(len(finite))))*depths[finite,None]).astype(np.float32).astype(float)
    world = (camera + local @ head[:3,:3].T).astype(np.float32).astype(float)
    delta = world-origin
    length = np.linalg.norm(delta,axis=1)
    z = delta @ head[:3,2]
    valid = (z>=near) & (z<=far) & (length>0) & (length-.025>near*length/np.maximum(z,1e-20))
    finite,world,delta,length,z=(x[valid] for x in (finite,world,delta,length,z))
    start = origin + delta*(near/z)[:,None]
    endpoint = np.where((kind[finite]==2)[:,None],world-delta*(.025/length)[:,None],world).astype(np.float32).astype(float)
    valid = np.linalg.norm(endpoint-start,axis=1)>=.05
    return finite[valid],start[valid].astype(np.float32).astype(float),endpoint[valid],(kind[finite[valid]]==1).astype(np.uint8)
