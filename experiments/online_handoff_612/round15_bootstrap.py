"""User-approved prior retention with sensor-only exclusion of mount cells."""
import argparse,ctypes as ct,os,shlex,subprocess
from pathlib import Path
from zipfile import ZipFile
import numpy as np
from round14_bootstrap import Model,pool,run,packed,WORDS
from round14_prior_inputs import TAGS
from monitor_grid_replay import trace_grids
from audit_mount_envelope import replay
from run_round8_regression import STUDY,load,save,digest


class PriorRetainingModel(Model):
    def __init__(self,root,out):
        super().__init__(root,out,retain_evidenced_mount=True)

    def observe(self,q,known):
        free,occupied,counts=super().observe(q,known)
        free[self.mask]=False
        return free,occupied,counts

    def variants(self):
        values=super().variants()
        save(self.out/'variants.json',{k:dict(prior_cells=int(v.sum()),policy='Preserve full original prior; sensor updates never add mount cells') for k,v in values.items()})
        return values


def parity(root,model):
    destination=model.out/'parity';destination.mkdir(exist_ok=True)
    source=Path(__file__).with_name('round15_distance_parity.cpp');binary=destination/'production_sdf.so'
    flags=shlex.split(subprocess.check_output(['pkg-config','--cflags','--libs','fcl'],text=True))
    include=Path(__file__).resolve().parents[2]/'src/care_confidence_map/include'
    subprocess.run(['c++','-std=c++14','-O3','-fPIC','-shared','-fopenmp','-I'+str(include),str(source),'-o',str(binary),*flags],check=True)
    lib=ct.CDLL(str(binary));a=np.ctypeslib.ndpointer
    d=a(np.float64,flags='C_CONTIGUOUS');i=a(np.int32,flags='C_CONTIGUOUS');u=a(np.uint64,flags='C_CONTIGUOUS');b=a(np.uint8,flags='C_CONTIGUOUS')
    lib.round15_parity.argtypes=[d,ct.c_int,i,d,i,ct.c_int,d,i,ct.c_int,b,i,d,d,d,d,u]
    coords=np.stack(np.meshgrid(np.arange(-1,39),np.arange(-1,39),np.arange(-1,24),indexing='ij'),axis=-1).reshape(-1,3)
    inside=np.all((coords>=0)&(coords<np.array(replay.SHAPE)),axis=1)
    ids=np.full(len(coords),-1,np.int32);ids[inside]=np.ravel_multi_index(coords[inside].T,replay.SHAPE)
    xyz=np.ascontiguousarray(coords*replay.RES+replay.LO)
    reports=[]
    for tag,stage,key in [('c624m1014e1retry1','c','large'),('c624hempty014e1','h','small')]:
        out=root/STUDY/'612_round14';physical=np.load(out/stage/'metrics'/tag/(tag+'_physical.npz'))
        samples=np.linspace(0,len(physical['q'])-1,1000,dtype=int);q=physical['q'][samples]
        events=[dict(grid_stamp_ns=int(physical['map_stamp_ns'][j]),grid_seq=int(physical['map_seq'][j])) for j in samples]
        rt=root/'.runtime_tmp'/tag/'baseline/fixed/runtime';archive=next(rt.glob('*live_'+tag+'.zip'))
        with ZipFile(archive) as z:lookup=trace_grids(z,events)
        keys=sorted(lookup);numbers={k:j for j,k in enumerate(keys)}
        grids=np.ascontiguousarray(np.stack([lookup[k] for k in keys]));indices=np.asarray([numbers[(r['grid_stamp_ns'],r['grid_seq'])] for r in events],np.int32)
        body,_=model.opt.frames(q);body=np.ascontiguousarray(body[:,:model.opt.nbody])
        native=np.zeros((len(q),8));offline=np.zeros_like(native);error=np.zeros(len(q));requirements=np.zeros((len(q),WORDS),np.uint64)
        lib.round15_parity(body,len(q),model.kinds,model.sizes,model.owners,model.opt.nbody,xyz,ids,len(xyz),grids,indices,model.r,native,offline,error,requirements)
        h,r,v=model.requirements(q);missing=r&np.stack([packed(grids[j]==0) for j in indices])
        reference=physical['distances_m'][samples];links=list(physical['links']);ordered=np.stack([native[:,1+['link1','link2','link3','link4','wrist_link1','wrist_link2','wrist_link3'].index(l)] for l in links],axis=1)
        maximum=float(np.max(abs(reference-ordered)));set_mismatch=int(np.count_nonzero(missing!=requirements))
        prior=np.load(root/STUDY/'612_round14/p1'/TAGS[0]/'native_priors.npz')[key]
        receipt=load(out/'evidence'/tag/'summary.json')
        start_ok=receipt['exact_registered_prior_matches'] and all(prior[j] for j in (16147,16170,16193,17021,17044,17067,17895,17918,17941))
        record=dict(tag=tag,poses=1000,source_archive_sha256=digest(archive),native_sdf_vs_bootstrap_error_m=float(error.max()),
            recorded_full_body_audit_vs_native_error_m=maximum,r0_unknown_set_mismatched_words=set_mismatch,
            initial_prior_cells=int(prior.sum()),initial_prior_matches_recorded_native_grid=bool(start_ok),
            passed=bool(start_ok and maximum<=1e-6 and error.max()<=1e-6 and not set_mismatch),
            reference_scope='Production SDF replay on exact recorded grid versions; original online stream does not publish a full per-link minimum vector. Existing recorded physical audit is a separate comparator.')
        np.savez_compressed(destination/(tag+'.npz'),q=q,t_ns=physical['t_ns'][samples],native=native,offline=offline,errors=error,requirements=requirements,bootstrap_missing=missing)
        reports.append(record);save(destination/'summary.json',dict(rows=reports,passed=all(r['passed'] for r in reports)));print(record,flush=True)
    return all(r['passed'] for r in reports)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--parity-only',action='store_true');p.add_argument('--variant',default='P1227');p.add_argument('--mode',choices=['h','r0'],default='h');a=p.parse_args()
    if os.environ.get('CARE_BOOTSTRAP_RETAIN_PRIOR')!='true':raise RuntimeError('CARE_BOOTSTRAP_RETAIN_PRIOR defaults off; enable for the user-approved offline protocol')
    model=PriorRetainingModel(a.workspace,a.workspace/STUDY/'612_round15/p2');variants=model.variants()
    receipt=model.out/'parity/summary.json'
    ok=load(receipt)['passed'] if receipt.exists() else parity(a.workspace,model)
    if not ok:raise RuntimeError('Stop P2 only: distance parity did not pass')
    if not a.parity_only:
        original=a.workspace/STUDY/'612_round14/p2/pool.npz';target=model.out/'pool.npz'
        if not target.exists():target.symlink_to(original)
        result=run(model,pool(model),a.variant,variants[a.variant],a.mode)
        result['mount_policy']='full prior retained; sensor updates excluded from mount mask';result.pop('retain_evidenced_mount_counterfactual',None)
        save(model.out/(a.variant+'_'+a.mode)/'result.json',result)
        if a.variant=='P1227' and not result['arrived']:raise RuntimeError('Stop P2 only: positive control not reached in sampled roadmap')
