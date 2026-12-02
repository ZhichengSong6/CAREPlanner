"""C2 cubic fit with measured-time velocity/acceleration bounds, solved as sparse LPs."""
import numpy as np
from scipy.interpolate import BSpline,PPoly
from scipy.optimize import linprog
from scipy import sparse

def fit(t,q,vmax,amax,spacing=.02):
    inner=np.arange(spacing,t[-1]-1e-10,spacing);knots=np.r_[[t[0]]*4,inner,[t[-1]]*4];n=len(knots)-4
    basis=BSpline(knots,np.eye(n),3)
    B=sparse.csr_matrix(basis(t));edge=np.unique(knots);vgrid=np.unique(np.r_[edge,(edge[:-1]+edge[1:])/2]);agrid=edge
    A=sparse.csr_matrix(basis(agrid,2));equal=sparse.csr_matrix(basis([t[0],t[-1]],1));fits=[];errors=[]
    for j in range(7):
        points=vgrid.copy();sol=None
        for iteration in range(40):
            V=sparse.csr_matrix(basis(points,1));ones=sparse.csr_matrix(np.ones((len(t),1)));zero=lambda count:sparse.csr_matrix((count,1))
            matrix=sparse.vstack([sparse.hstack([B,-ones]),sparse.hstack([-B,-ones]),
                 sparse.hstack([V,zero(len(points))]),sparse.hstack([-V,zero(len(points))]),
                 sparse.hstack([A,zero(len(agrid))]),sparse.hstack([-A,zero(len(agrid))])],format='csr')
            rhs=np.r_[q[:,j],-q[:,j],np.full(2*len(points),vmax[j]*(1-1e-4)),np.full(2*len(agrid),amax[j]*(1-1e-4))]
            result=linprog(np.r_[np.zeros(n),1.],A_ub=matrix,b_ub=rhs,A_eq=sparse.hstack([equal,zero(2)]),b_eq=np.zeros(2),bounds=[(None,None)]*n+[(0,None)],method='highs',options={'primal_feasibility_tolerance':1e-9,'dual_feasibility_tolerance':1e-9})
            if not result.success:raise ValueError('Constrained C2 fit LP '+result.message)
            sol=BSpline(knots,result.x[:n],3);poly=PPoly.from_spline(sol);roots=poly.derivative(2).roots(extrapolate=False);roots=roots[np.isfinite(roots)&(roots>=t[0])&(roots<=t[-1])]
            bad=roots[abs(sol(roots,1))>vmax[j]*(1+1e-8)]
            if not len(bad):break
            points=np.unique(np.r_[points,bad])
        else:raise ValueError('Continuous velocity cuts did not converge')
        fits.append(PPoly.from_spline(sol));errors.append(float(result.x[-1]));print('bounded spline joint',j,'Chebyshev error_rad',result.x[-1],flush=True)
    active=np.flatnonzero(np.diff(knots)>1e-12);coeff=np.stack([f.c[:,active] for f in fits],axis=2);curve=PPoly(coeff,np.r_[knots[active],knots[active[-1]+1]])
    return curve,errors
