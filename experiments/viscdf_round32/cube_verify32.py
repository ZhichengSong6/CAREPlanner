"""CUBE-4: native ABI versus independently constructed exact-library queries.

The C++ implementation and Python reference share the HPP-FCL geometry family;
this verifies dimensions/poses/type/ABI, not an independent GJK algorithm.
An analytic sphere/AABB check is additionally independent of FCL.
"""
import numpy as np
from scipy.spatial.transform import Rotation
from common32 import OUT,HERE,sha,save,time
from cube_geometry32 import NativeCubes


def run():
    import hppfcl as fcl
    kernel=NativeCubes();rng=np.random.default_rng(2026112620)
    count=100000;maximum=0.;sphere_max=0.;collision_mismatch=0;counts={0:0,1:0,2:0};worst=None
    began=time.time_ns();cube=fcl.Box(.05,.05,.05)
    request=fcl.DistanceRequest(True)
    if hasattr(request,'gjk_tolerance'):request.gjk_tolerance=1e-9
    for i in range(count):
        kind=i%3;rotation=Rotation.random(random_state=rng).as_matrix()
        center=rng.uniform(-1,1,3);half=rng.uniform(.005,.15,3)
        radius=float(rng.uniform(.005,.15));length=float(rng.uniform(.005,.2))
        point=center+rng.normal(0,.15 if i%2 else .04,3)
        shape=np.r_[kind,center,rotation.ravel(order='F'),half,radius,length]
        actual=float(kernel.distances([shape],[point])[0,0])
        primitive=fcl.Box(*(2*half)) if kind==0 else fcl.Cylinder(radius,2*length) if kind==1 else fcl.Sphere(radius)
        result=fcl.DistanceResult()
        reference=float(fcl.distance(primitive,fcl.Transform3f(rotation,center),cube,
            fcl.Transform3f(np.eye(3),point),request,result))
        # Inside/intersecting convex solids, unsigned separation is exactly0.
        # Negative penetration conventions differ across FCL API versions.
        error=abs(max(0.,actual)-max(0.,reference))
        collision_mismatch+=int((actual<0)!=(reference<0))
        if error>maximum:
            maximum=error;worst=dict(index=i,kind=kind,actual_m=actual,reference_m=reference,shape=shape.tolist(),cube_center=point.tolist())
        if kind==2:
            exact=max(0.,float(np.linalg.norm(np.maximum(abs(center-point)-.025,0)))-radius)
            sphere_max=max(sphere_max,abs(max(0.,actual)-exact))
        counts[kind]+=1
        if (i+1)%10000==0:print('CUBE4',i+1,'max_error_mm',maximum*1000,flush=True)
    save(OUT/'CUBE/CUBE4.json',dict(samples=count,counts=counts,
        maximum_unsigned_error_m=maximum,analytic_sphere_AABB_max_error_m=sphere_max,
        penetration_sign_disagreements=collision_mismatch,worst=worst,
        passed=maximum<=1e-5 and sphere_max<=1e-5 and collision_mismatch==0,
        cpp_library='HPP-FCL ROS shared library',reference='independently constructed Python HPP-FCL shapes and poses; analytic sphere/AABB subset',
        shared_kernel_limit='Cross-binding/layout validation, not an independent implementation of GJK',
        negative_distance_policy='Negative penetration always rejects; unsigned0 overlap used only for comparison, never convert an online negative into acceptance',
        seed=2026112620,began_wall_ns=began,ended_wall_ns=time.time_ns(),source_sha256=sha(__file__)))


if __name__=='__main__':run()
