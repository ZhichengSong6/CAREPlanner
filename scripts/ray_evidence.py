"""ToF transport decoding and evidence intervals in axial optical depth."""
import numpy as np

def array(msg):
    types={1:'i1',2:'u1',3:'<i2',4:'<u2',5:'<i4',6:'<u4',7:'<f4',8:'<f8'}
    dtype=np.dtype(dict(names=[f.name for f in msg.fields],formats=[types[f.datatype] for f in msg.fields],offsets=[f.offset for f in msg.fields],itemsize=msg.point_step))
    assert not msg.is_bigendian and msg.row_step==msg.width*msg.point_step
    return np.frombuffer(msg.data,dtype=dtype,count=msg.width*msg.height)

def intervals(origin, endpoint, sensor_ids, hit, forward_axes, near=.15, far=.75, guard=.025):
    origin=np.asarray(origin,dtype=float);endpoint=np.asarray(endpoint,dtype=float)
    delta=endpoint-origin;length=np.linalg.norm(delta,axis=1)
    axes=np.asarray(forward_axes)[np.clip(sensor_ids,0,len(forward_axes)-1)]
    depth=np.einsum('ij,ij->i',delta,axes)
    valid=(hit!=0)&(sensor_ids>=0)&(sensor_ids<len(forward_axes))
    valid &= np.isfinite(origin).all(axis=1)&np.isfinite(endpoint).all(axis=1)
    valid &= (depth>=near)&(depth<=far)&(length>0)
    start=np.full(len(length),np.inf)
    start[valid]=near*length[valid]/depth[valid]
    end=length-guard
    return valid, start, end

def simulated_no_returns(sensor_ids, hit, depth, far):
    """Select the synthetic far-plane endpoints of an attested Gazebo stream."""
    return ((hit == 0) & (sensor_ids >= 0) & (sensor_ids < 8)
            & (np.abs(depth - far) <= 1e-4))

def validate():
    # Axial near plane matters for diagonal rays; finite hits preserve evidence
    # beyond that plane, while invalid/no-return samples establish none.
    axes=np.array([[0.,0.,1.]])
    o=np.zeros((4,3));e=np.array([[0,0,.5],[.3,0,.4],[0,0,.75],[0,0,.1]])
    valid,start,end=intervals(o,e,np.zeros(4,dtype=int),np.array([1,1,0,1]),axes)
    assert valid.tolist()==[True,True,False,False]
    assert np.allclose(start[:2],[.15,.1875]) and np.allclose(end[:2],[.475,.475])
    assert start[1]*.4/.5>=.15-1e-12
    return True


def free_sample_points(rays, *, all_free=False, near_guard=False):
    """Sample the mapper's half-open 25 mm lattice on adapter output."""
    origin = np.column_stack([rays['origin_' + axis] for axis in 'xyz']).astype(float)
    end = np.column_stack([rays[axis] for axis in 'xyz']).astype(float)
    delta = end - origin
    length = np.linalg.norm(delta, axis=1)
    selected = rays['hit'] != 0
    if all_free and 'evidence_kind' in rays.dtype.names:
        selected |= ((rays['hit'] == 0) & np.isin(rays['evidence_kind'], [1, 2]))
    selected &= ((rays['sensor_id'] >= 0) & (rays['sensor_id'] < 8)
                 & np.isfinite(origin).all(axis=1) & np.isfinite(end).all(axis=1)
                 & (length >= .05) & (length <= 1.5))
    origin, delta, length = origin[selected], delta[selected], length[selected]
    if not len(length):
        return np.empty((0, 3))
    end_distance = length - np.where(rays['hit'][selected] != 0, .025, 0.)
    unit = delta / length[:, None]
    points = []
    distance = 0.
    while distance < end_distance.max():
        active = distance < end_distance
        points.append(origin[active] + unit[active] * distance)
        distance += .025
    # The existing native mapper also includes the measured self-return
    # endpoint. Synthetic no-return endpoints are excluded. G uses a uniformly
    # half-open free segment for both kinds.
    if not near_guard and 'evidence_kind' in rays.dtype.names and all_free:
        self_returns = rays[selected]['evidence_kind'] == 1
        if self_returns.any(): points.append(end[selected][self_returns])
    return np.concatenate(points, axis=0) if points else np.empty((0, 3))
