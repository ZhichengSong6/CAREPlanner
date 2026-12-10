"""Offline cube metrics; native flat cylinders, OBBs and spheres stay distinct."""
import ctypes as ct
import heapq
import itertools
import numpy as np
from scipy.spatial import cKDTree
from common32 import TMP


class NativeCubes:
    def __init__(self,library=None):
        self.library=library or TMP/'CUBE/cube_kernel32.so'
        self.lib=ct.CDLL(str(self.library))
        arr=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
        self.lib.cube_distances32.argtypes=[arr,ct.c_int,arr,ct.c_int,ct.c_double,arr]
        self.lib.cube_error32.restype=ct.c_char_p

    def distances(self,shapes,centers):
        shapes=np.ascontiguousarray(shapes,float).reshape(-1,18)
        centers=np.ascontiguousarray(centers,float).reshape(-1,3)
        if not len(centers):return np.empty((len(shapes),0))
        output=np.empty((len(shapes),len(centers)))
        if self.lib.cube_distances32(shapes,len(shapes),centers,len(centers),.05,output):
            raise RuntimeError(self.lib.cube_error32().decode())
        return output


class OccupiedUnion:
    def __init__(self,centers):
        self.centers=np.asarray(centers,float).reshape(-1,3)
        self.tree=cKDTree(self.centers) if len(self.centers) else None

    def distance(self,point):
        if self.tree is None:return float('inf')
        point=np.asarray(point,float)
        _,idx=self.tree.query(point)
        best=float(np.linalg.norm(np.maximum(abs(self.centers[idx]-point)-.025,0)))
        # Every cube with a closer point has its center within this radius.
        ids=self.tree.query_ball_point(point,best+np.sqrt(3)*.025+1e-12)
        return float(np.min(np.linalg.norm(np.maximum(abs(self.centers[ids]-point)-.025,0),axis=1)))

    def maximum_over_box(self,lo,hi,tolerance=.0001,max_nodes=200000,known_global_lower=0.):
        """One-sided certified maximum, including interior maxima of min-distance.

        Distance to a closed union is1-Lipschitz. Evaluated center/corner
        distances are lower bounds on the maximum; center+half-diagonal is
        an upper bound. Budget exhaustion returns its remaining upper bound,
        never presents corners alone as an exact maximum.
        """
        lo,hi=np.asarray(lo,float),np.asarray(hi,float)
        if np.any(hi<lo):raise ValueError('empty intersection')
        if self.tree is None:return dict(lower=float('inf'),upper=float('inf'),nodes=0)
        serial=itertools.count();queue=[];lower=0.;nodes=0
        def push(a,b):
            nonlocal lower
            center=(a+b)/2;d=self.distance(center)
            lower=max(lower,d)
            for bits in itertools.product((0,1),repeat=3):
                lower=max(lower,self.distance(np.where(bits,b,a)))
            upper=d+float(np.linalg.norm(b-a))/2
            _,nearest=self.tree.query(center)
            farthest=np.maximum(abs(a-self.centers[nearest]),abs(b-self.centers[nearest]))
            # A single convex cube supplies an additional valid global bound.
            # This also proves exactly0 for a region contained in that cube.
            upper=min(upper,float(np.linalg.norm(np.maximum(farthest-.025,0))))
            heapq.heappush(queue,(-upper,next(serial),a,b))
        push(lo,hi)
        while queue and -queue[0][0]>max(lower,known_global_lower)+tolerance and nodes<max_nodes:
            negative,_,a,b=heapq.heappop(queue)
            if -negative<=lower+tolerance:continue
            axis=int(np.argmax(b-a));mid=(a[axis]+b[axis])/2
            left=b.copy();left[axis]=mid;right=a.copy();right[axis]=mid
            push(a,left);push(right,b);nodes+=1
        upper=max(lower,-queue[0][0] if queue else lower)
        return dict(lower=lower,upper=upper,nodes=nodes,
                    tolerance_m=tolerance,converged=upper-lower<=tolerance,
                    known_global_lower_m=known_global_lower)
