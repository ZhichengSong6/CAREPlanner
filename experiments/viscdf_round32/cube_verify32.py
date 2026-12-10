"""CUBE-4: native convex ABI versus independently built polyhedral geometry.

Box reference is an exact triangle solid; sphere/AABB is analytic. Flat capped
cylinder reference has1024 sides with a separately reported Hausdorff bound.
The reference and implementation use different FCL geometry representations.
"""
import ctypes as ct
import numpy as np
from scipy.spatial.transform import Rotation
from common32 import OUT,TMP,sha,save,time
from cube_geometry32 import NativeCubes


def run(reference_v2=False,production_flags=False,libfcl_candidate=False):
    candidate_name='cube_kernel32_libfcl.so' if libfcl_candidate else 'cube_kernel32_production_flags.so' if production_flags else 'cube_kernel32.so'
    kernel=NativeCubes(TMP/'CUBE'/candidate_name);rng=np.random.default_rng(2026112620)
    library=TMP/'CUBE'/('cube_reference32_libfcl_mesh.so' if libfcl_candidate else 'cube_reference32_v2.so' if reference_v2 else 'cube_reference32.so');ref=ct.CDLL(str(library))
    array=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS')
    ref.cube_reference32.argtypes=[ct.c_int,array,array,array,array]
    ref.cube_reference32.restype=ct.c_double
    count=100000;maximum=0.;sphere_max=0.;counts={0:0,1:0,2:0};worst=None
    began=time.time_ns();catalog=[]
    for _ in range(32):
        catalog.append(dict(half=rng.uniform(.005,.15,3),radius=float(rng.uniform(.005,.15)),length=float(rng.uniform(.005,.2))))
    radius_max=max(r['radius'] for r in catalog)
    mesh_error=0. if reference_v2 and not libfcl_candidate else radius_max*(1-np.cos(np.pi/1024))
    for i in range(count):
        kind=i%3;dimensions=catalog[int(rng.integers(len(catalog)))];rotation=Rotation.random(random_state=rng).as_matrix()
        center=rng.uniform(-1,1,3);half=dimensions['half'];radius=dimensions['radius'];length=dimensions['length']
        point=center+rng.normal(0,.15 if i%2 else .04,3)
        shape=np.r_[kind,center,rotation.ravel(order='F'),half,radius,length]
        actual=float(kernel.distances([shape],[point])[0,0])
        dims=np.ascontiguousarray(half if kind==0 else [radius,length,0.],float)
        reference=float(ref.cube_reference32(kind,dims,np.ascontiguousarray(rotation).ravel(),
            np.ascontiguousarray(center),np.ascontiguousarray(point)))
        if not np.isfinite(reference):raise RuntimeError('Nonfinite independent geometry reference')
        error=abs(max(0.,actual)-reference)
        if error>maximum:
            maximum=error;worst=dict(index=i,kind=kind,actual_m=actual,reference_m=reference,shape=shape.tolist(),cube_center=point.tolist())
        if kind==2:
            exact=max(0.,float(np.linalg.norm(np.maximum(abs(center-point)-.025,0)))-radius)
            sphere_max=max(sphere_max,abs(max(0.,actual)-exact))
        counts[kind]+=1
        if (i+1)%10000==0:print('CUBE4',i+1,'max_error_mm',maximum*1000,flush=True)
    destination=OUT/'CUBE'/('CUBE4_libfcl_mesh_reference.json' if libfcl_candidate else 'CUBE4_production_flags.json' if production_flags else 'CUBE4_libFCL.json' if reference_v2 else 'CUBE4.json')
    if destination.exists():raise RuntimeError('Do not overwrite a completed numerical trial')
    save(destination,dict(samples=count,counts=counts,
        maximum_unsigned_error_m=maximum,analytic_sphere_AABB_max_error_m=sphere_max,
        cylinder_reference_Hausdorff_bound_m=float(mesh_error),worst=worst,
        passed=maximum<=1e-5 and sphere_max<=1e-5,
        implementation='Native OBB/flatCylinder/Sphere versus Box convex '+('libFCL' if libfcl_candidate else 'HPP-FCL')+' query',
        candidate_library=str(kernel.library),candidate_library_sha256=sha(kernel.library),
        reference='Separate libFCL12-triangle boxes,1024-sided capped-cylinder meshes, analytic sphere/AABB' if libfcl_candidate else 'Independent libFCL exact Box/Cylinder/Sphere versus Box' if reference_v2 else 'Separate12-triangle boxes,1024-sided capped-cylinder meshes, analytic sphere/AABB',
        reference_library=str(library),reference_library_sha256=sha(library),
        reference_approximation='Different convex-solid and BVH/triangle representations; analytic spheres. Cylinder reference Hausdorff bound stated.' if libfcl_candidate else 'No tessellation; different libFCL and HPP-FCL implementations' if reference_v2 else 'Cylinder mesh is inscribed; its geometric approximation error is explicitly bounded. Boxes/spheres exact; both numerical FCL queries share a library but different geometric representations.',
        negative_distance_policy='Online negative always rejects; max(0,d) is unsigned solid separation for this comparison only',
        seed=2026112620,catalogs=32,near_configuration_fraction=.5,began_wall_ns=began,ended_wall_ns=time.time_ns(),source_sha256=sha(__file__)))


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--reference-v2',action='store_true');parser.add_argument('--production-flags',action='store_true');parser.add_argument('--libfcl-candidate',action='store_true')
    args=parser.parse_args();run(reference_v2=args.reference_v2,production_flags=args.production_flags,libfcl_candidate=args.libfcl_candidate)
