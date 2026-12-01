"""Exact sparse wrist/cell pairs, pruned only by enclosing-sphere distance."""
import numpy as np


def approaching_cells(body, measured, swept, grid, tree, margin):
    q=np.vstack((measured,np.unique(swept,axis=0)));n=len(q)
    frames={'base_link':(np.broadcast_to(np.eye(3),(n,3,3)),np.zeros((n,3)))}
    kin=body.task_model.kinematics
    def frame(name):
        if name not in frames:
            parent,origin,kind,axis,index=kin.frames[name];R,t=frame(parent)
            t=t+np.einsum('nij,j->ni',R,origin[:3,3]);R=R@origin[:3,:3]
            if kind in ('revolute','continuous'):
                outer,skew=kin.rotations[name];c=np.cos(q[:,index])[:,None,None];s=np.sin(q[:,index])[:,None,None]
                R=R@(c*np.eye(3)+(1-c)*outer+s*skew)
            frames[name]=(R,t)
        return frames[name]
    initial=np.full(len(grid),np.inf);later=initial.copy()
    for p in body.primitives:
        R,t=frame(p['link']);origin=p['origin'];t=t+np.einsum('nij,j->ni',R,origin[:3,3]);R=R@origin[:3,:3]
        g=p['geometry'];kind=p['type']
        radius=np.linalg.norm(np.asarray(g.size)*.5) if kind=='box' else np.hypot(g.radius,g.length*.5) if kind=='cylinder' else g.radius
        near=tree.query_ball_point(t,radius+margin+1e-8)
        lengths=np.array([len(x) for x in near],int)
        if not lengths.any():continue
        poses=np.repeat(np.arange(n),lengths);ids=np.concatenate([np.asarray(x,dtype=int) for x in near])
        local=np.einsum('ni,nij->nj',grid[ids]-t[poses],R[poses])
        if kind=='box':d=np.abs(local)-np.asarray(g.size)*.5
        elif kind=='cylinder':d=np.stack((np.linalg.norm(local[:,:2],axis=1)-g.radius,np.abs(local[:,2])-g.length*.5),axis=1)
        else:
            value=np.linalg.norm(local,axis=1)-g.radius;d=None
        if d is not None:value=np.linalg.norm(np.maximum(d,0.),axis=1)+np.minimum(d.max(axis=1),0.)
        np.minimum.at(initial,ids[poses==0],value[poses==0])
        np.minimum.at(later,ids[poses!=0],value[poses!=0])
    crossing=np.flatnonzero(later<np.minimum(initial,margin)-1e-5)
    return crossing[np.argsort(later[crossing],kind='stable')]
