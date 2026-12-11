"""Bulk O3 labels for a fixed candidate batch and a single frozen map."""
import numpy as np


def bulk_labels(gain, candidates, points):
    poses = np.asarray(candidates, float).reshape(-1,7)
    points = np.asarray(points, float).reshape(-1,3)
    if not np.isfinite(poses).all() or not np.isfinite(points).all():
        raise ValueError('Finite candidate and point coordinates required')
    heads, body = gain.oracle.frames(poses)
    origin = heads[:,:,:3,3]
    rotation = heads[:,:,:3,:3]
    htan, vtan = np.tan(gain.oracle.hfov/2), np.tan(gain.oracle.vfov/2)
    result = np.zeros((len(poses), len(points),8), dtype=bool)
    cancel = getattr(gain, 'check_cancel', None)
    # All candidates share a map. Process a slab at a time to cap the
    # candidate × point × sensor working set and cooperate with cancellation.
    for left in range(0, len(points), 2048):
        if cancel is not None:
            cancel()
        slab = points[left:left+2048]
        relative = slab[None,:,None,:]-origin[:,None,:,:]
        lens = np.einsum('msji,mnsj->mnsi',rotation,relative)
        x,y,z = np.moveaxis(lens,-1,0)
        eligible = (abs(x)<=z*htan)&(abs(y)<=z*vtan)&(z>=.02)&(z<=.75)
        candidate_ids, pointer = np.where(eligible.any(axis=2))
        for offset in range(0,len(pointer),4096):
            if cancel is not None:
                cancel()
            i = candidate_ids[offset:offset+4096]
            j = pointer[offset:offset+4096]
            pts = np.ascontiguousarray(slab[j])
            h = np.ascontiguousarray(heads[i])
            b = np.ascontiguousarray(body[i])
            mask = np.ascontiguousarray(eligible[i,j], dtype=np.uint8)
            blocked = np.zeros(mask.shape, np.uint8)
            gain.oracle.lib.a1_occluded(gain.oracle.handles,b,h,pts,mask,
                                       len(pts),len(gain.oracle.parts),blocked)
            local_z = z[i,j]
            start = h[:,:,:3,3]
            direction = pts[:,None,:]-start
            dz = direction[:,:,2]
            ratio = np.divide(-start[:,:,2],dz,out=np.full(dz.shape,np.inf),where=abs(dz)>1e-15)
            near = np.divide(.02,local_z,out=np.full(local_z.shape,np.inf),where=local_z>0)
            scene = (ratio>near)&(ratio<1.-1e-9)
            parallel = abs(direction)<1e-15
            for low,high in gain.boxes:
                outside = np.any(parallel&((start<low)|(start>high)),axis=2)
                first = np.divide(low-start,direction,out=np.zeros_like(direction),where=~parallel)
                second = np.divide(high-start,direction,out=np.zeros_like(direction),where=~parallel)
                entry = np.where(parallel,-np.inf,np.minimum(first,second)).max(axis=2)
                exit = np.where(parallel,np.inf,np.maximum(first,second)).min(axis=2)
                scene |= ~outside&(entry<=exit)&(exit>=near)&(entry<1.-1e-9)
            result[i,left+j] = mask.astype(bool)&~blocked.astype(bool)&~scene
    return result


def native_bulk_labels(gain, candidates, points):
    import ctypes as ct
    poses = np.ascontiguousarray(candidates,dtype=float).reshape(-1,7)
    points = np.ascontiguousarray(points,dtype=float).reshape(-1,3)
    if not np.isfinite(poses).all() or not np.isfinite(points).all():
        raise ValueError('Finite candidate and point coordinates required')
    heads, body = [np.ascontiguousarray(x) for x in gain.oracle.frames(poses)]
    boxes = np.ascontiguousarray(gain.boxes,dtype=float).reshape(-1,6)
    result = np.empty((len(poses),len(points),8),dtype=np.uint8)
    lib = gain.oracle.lib.etp_o3_labels_batch
    array = np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    flags = np.ctypeslib.ndpointer(np.uint8,flags='C_CONTIGUOUS')
    lib.argtypes=[ct.POINTER(ct.c_void_p),array,array,array,array,
                  ct.c_int,ct.c_int,ct.c_int,ct.c_int,ct.c_double,ct.c_double,flags]
    lib.restype=None
    cancel=getattr(gain,'check_cancel',None)
    # Keep work cancellable at bounded batches of sensor/candidate/point combinations.
    for begin in range(0,len(poses),4):
        if cancel is not None:
            cancel()
        end=min(begin+4,len(poses))
        lib(gain.oracle.handles,body[begin:end],heads[begin:end],points,boxes,
            end-begin,len(points),len(gain.oracle.parts),len(boxes),
            np.tan(gain.oracle.hfov/2),np.tan(gain.oracle.vfov/2),result[begin:end])
    return result.astype(bool)
