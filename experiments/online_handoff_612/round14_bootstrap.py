"""Finite sampled bootstrap closure. Negative results are budget-limited, not proofs."""
import argparse
from collections import deque
import heapq
from concurrent.futures import ThreadPoolExecutor
import ctypes as ct
import hashlib
import os,subprocess,shlex,tempfile
from pathlib import Path
import time
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial import cKDTree
import yaml
from audit_mount_envelope import replay
from audit_initial_prior import geometric_memberships
from brake_start_trials import joint_limits, kinematics
from oracle_path import LINKS
from oracle_ray_model import DepthOracle, FRAMES
from round14_prior_inputs import TAGS
from run_round8_regression import STUDY, load, save

WORDS=(replay.N+63)//64


def kernel():
    source=Path(__file__).with_name('round14_geometry.cpp')
    material=b''.join(source.with_name(name).read_bytes() for name in ('round14_geometry.cpp','oracle_clearance.cpp','oracle_raster.cpp'))
    key=hashlib.sha256(material).hexdigest();folder=Path(tempfile.gettempdir())/('care_geometry_oracle_'+str(os.getuid()));folder.mkdir(mode=0o700,exist_ok=True)
    binary=folder/('closure_'+key[:20]+'.so')
    if not binary.exists():
        fd,tmp=tempfile.mkstemp(suffix='.so',dir=folder);os.close(fd)
        try:
            flags=shlex.split(subprocess.check_output(['pkg-config','--cflags','--libs','fcl'],text=True))
            subprocess.run(['c++','-std=c++14','-O3','-fPIC','-shared','-fopenmp',str(source),'-o',tmp]+flags,check=True)
            os.replace(tmp,binary)
        finally:
            if os.path.exists(tmp):os.unlink(tmp)
    return ct.CDLL(str(binary)),key


def packed(mask):
    padded=np.zeros(WORDS*64,np.uint8);padded[:replay.N]=mask
    return np.packbits(padded.reshape(-1,8),axis=1,bitorder='little').ravel().view(np.uint64)


class Model:
    def __init__(self,root,out,retain_evidenced_mount=False):
        self.root,self.out=root,out;out.mkdir(parents=True,exist_ok=True)
        self.retain_evidenced_mount=retain_evidenced_mount
        runtime=root/'.runtime_tmp/c623m0l014e1retry1/baseline/fixed/runtime'
        robot=runtime/'src/arm_description/urdf'
        render=ET.parse(robot/'Arm.urdf')
        for sensor in render.findall('.//sensor[@type="depth"]'):
            sensor.find('camera/clip/near').text='0.02'
            sensor.find('plugin/pointCloudCutoff').text='0.02'
        render.write(out/'render_002.urdf')
        self.opt=DepthOracle(out/'render_002.urdf',robot/'Arm_with_self_filter_collision.urdf',runtime/'src/arm_description/worlds/maixsense_empty.world',8)
        self.kinds=np.ascontiguousarray(self.opt.kinds[:self.opt.nbody]);self.sizes=np.ascontiguousarray(self.opt.sizes[:self.opt.nbody])
        self.owners=np.asarray([LINKS.index(l) for l in self.opt.links],np.int32)
        d=load(root/STUDY/'612_round10/j1/i3a/deployment.json');table=load(Path(d['approved_unified_file']))
        self.r=np.asarray([0.]+[table['links'][l]['r_m'][0] for l in LINKS[1:]])
        self.lever=np.asarray([v for v in kinematics(self.opt.robot)[1].values()])
        self.lib,self.kernel_sha256=kernel();arr=np.ctypeslib.ndpointer
        a=arr(np.float64,flags='C_CONTIGUOUS');i=arr(np.int32,flags='C_CONTIGUOUS');u=arr(np.uint64,flags='C_CONTIGUOUS');b=arr(np.uint8,flags='C_CONTIGUOUS')
        self.lib.closure_requirements.argtypes=[a,ct.c_int,i,a,i,ct.c_int,a,u,u,b]
        self.lib.closure_guarded_map.argtypes=[a,a,i,a,ct.c_int,a,ct.c_int,a,b,b,b,b,i]
        priors=np.load(root/STUDY/'612_round14/p1'/TAGS[0]/'native_priors.npz')
        self.q0=priors['q0'];self.small=priors['small'];self.large=priors['large']
        self.mask=np.zeros(replay.N,bool)
        for row in load(root/STUDY/'612_round2/fixed_mount_voxels.json')['voxels']:
            self.mask[np.ravel_multi_index(tuple(row['index']),replay.SHAPE)]=True
        physical=np.load(root/STUDY/'612_round13/floor'/TAGS[0]/(TAGS[0]+'_physical.npz'))
        # A successful measured path supplies roadmap vertices only; every edge
        # and every optical update is rechecked under each candidate known set.
        q=physical['q'];indices=[0]
        for k in range(1,len(q)):
            if np.linalg.norm(q[k]-q[indices[-1]])>.004:indices.append(k)
        indices.append(len(q)-1)
        self.witness=np.vstack([self.q0,q[indices]])
        self.goal_q=q[-1]
        self.goal_T=self.opt.robot.poses(['EE_link'],self.goal_q)['EE_link'][0]

    def requirements(self,q):
        q=np.atleast_2d(q);body,_=self.opt.frames(q)
        hard=np.zeros((len(q),WORDS),np.uint64);reserve=np.zeros_like(hard);valid=np.zeros(len(q),np.uint8)
        self.lib.closure_requirements(np.ascontiguousarray(body),len(q),self.kinds,self.sizes,self.owners,self.opt.nbody,self.r,hard,reserve,valid)
        return hard,reserve,valid

    def observe(self,q,known):
        body,heads=self.opt.frames(np.atleast_2d(q));body=body[0]
        state=np.zeros(replay.N,np.uint8);no=np.zeros(replay.N,np.uint8);counts=np.zeros(3,np.int32)
        for head in heads[0]:
            depths,_,classes=self.opt.rays(body,head)
            rotation=body[:,:3,:3].transpose(0,2,1);local=np.empty((len(body),3,4))
            local[:,:,:3]=rotation@head[:3,:3];local[:,:,3]=(rotation@(head[:3,3]-body[:,:3,3])[:,:,None])[:,:,0]
            self.lib.closure_guarded_map(np.ascontiguousarray(head[:3]),np.ascontiguousarray(local),
                self.kinds,self.sizes,self.opt.nbody,self.opt.pixels,len(depths),depths,classes,known,state,no,counts)
        occupied=state==2;free=((state==1)|(no!=0))&~occupied
        if not self.retain_evidenced_mount:free&=~self.mask
        return free,occupied,counts

    def variants(self):
        dep=np.load(self.root/STUDY/'612_round14/p1/dependency_union.npz')['mask']
        values={'P291':self.small.copy(),'Pdep':self.small|dep,'P1227':self.large.copy()}
        small=yaml.safe_load((self.root/'outputs/r1_unknown_task_lookahead_20261117/graduated_initial_prior_100mm_map.yaml').read_text())['current_body_prior']['link_inflation_radius']
        big=yaml.safe_load((self.root/'.runtime_tmp/c621_sources/phase_e/src/care_confidence_map/config/confidence_map_static_box_ray.yaml').read_text())['current_body_prior']['link_inflation_radius']
        for alpha in (.25,.5,.75):
            radii={l:small.get(l,0.)+alpha*(big.get(l,0.)-small.get(l,0.)) for l in self.opt.robot.geometry_by_link}
            values['Palpha'+str(alpha)]=geometric_memberships(self.opt.robot,self.q0,radii)[1]
        _,heads=self.opt.frames(self.q0);cone=self.small.copy();points=replay.COORDS
        for head in heads[0]:
            p=(points-head[:3,3])@head[:3,:3]
            inside=(p[:,2]>0)&(p[:,2]<.15)&(abs(p[:,0])<=p[:,2]*np.max(abs(self.opt.pixels[:,0])))&(abs(p[:,1])<=p[:,2]*np.max(abs(self.opt.pixels[:,1])))
            cone|=inside
        values['Pcone']=cone
        original_counts={name:int(value.sum()) for name,value in values.items()}
        if not self.retain_evidenced_mount:
            for v in values.values():v[self.mask]=False
        save(self.out/'variants.json',{k:dict(prior_cells=original_counts[k],effective_cells_after_mask=int(v.sum()),cell_rule='exact native P291/P1227; interpolated primitive centre membership; cone centre in sampled camera frustum') for k,v in values.items()})
        np.savez_compressed(self.out/'variants.npz',**values)
        return values


def pool(model,count=50000):
    path=model.out/'pool.npz'
    if path.exists():return np.load(path)
    rng=np.random.default_rng(6241401);limits=joint_limits(model.opt.robot);accepted=[];hard=[];reserve=[];valid=[]
    q=model.witness
    h,r,v=model.requirements(q);accepted.extend(q);hard.extend(h);reserve.extend(r);valid.extend(v)
    attempts=0
    while len(accepted)<count:
        n=min(10000,count-len(accepted)+2000);q=rng.uniform(limits[:,0],limits[:,1],(n,7))
        size=n//2;scale=10**rng.uniform(-3.,-.05,size)
        centers=model.witness[rng.integers(len(model.witness),size=size)]
        q[:size]=np.clip(centers+rng.normal(size=(size,7))*scale[:,None],limits[:,0],limits[:,1])
        h,r,v=model.requirements(q);ok=v!=0
        accepted.extend(q[ok]);hard.extend(h[ok]);reserve.extend(r[ok]);valid.extend(v[ok]);attempts+=n
        print('pool',len(accepted),'attempted',attempts,flush=True)
    q=np.asarray(accepted[:count]);h=np.asarray(hard[:count]);r=np.asarray(reserve[:count]);v=np.asarray(valid[:count])
    np.savez(path,q=q,hard=h,reserve=r,valid=v,witness_size=len(model.witness),attempts=attempts)
    return np.load(path)


def run(model,pool,variant,prior,mode,max_iterations=30,shared_edge_cache=None,certificate_sink=None):
    dest=model.out/(variant+'_'+mode);dest.mkdir(exist_ok=True)
    if (dest/'result.json').exists():return load(dest/'result.json')
    q=pool['q'];bits=pool['hard' if mode=='h' else 'reserve'];valid=(pool['valid']&(1 if mode=='h' else 2))!=0
    tree=cKDTree(q);neighbors=tree.query(q,k=33)[1][:,1:]
    known=prior.copy();occupied=np.zeros(replay.N,bool);start_counts=np.zeros(3,np.int64)
    # One second of static, identical image geometry. Repeat to settle the
    # near-guard dependency; stop when no further cells change.
    for _ in range(15):
        f,o,c=model.observe(model.q0,known.astype(np.uint8));new=(known|f)&~o
        if not model.retain_evidenced_mount:new&=~model.mask
        start_counts+=c;occupied|=o;new[occupied]=False
        if certificate_sink is not None:certificate_sink.observed([model.q0])
        if np.array_equal(new,known):break
        known=new
    projected=set();edge_cache={} if shared_edge_cache is None else shared_edge_cache;history=[];sequence=[];arrived=False;parent={0:None};blocked=set()
    goal_pose=model.opt.robot.poses(['EE_link'],q)['EE_link']
    # Use the recorded successful final pose as a target witness. It differs
    # from the nominal task goal by < 2 mm; tighter tolerances avoid false hits.
    dp=np.linalg.norm(goal_pose[:,:3,3]-model.goal_T[:3,3],axis=1)
    tr=np.einsum('nij,ij->n',goal_pose[:,:3,:3],model.goal_T[:3,:3]);angle=np.arccos(np.clip((tr-1)/2,-1,1))
    goals=(dp<=.015)&(angle<=.15)

    def edge(a,b,kbits):
        key=tuple(sorted((int(a),int(b))))
        if key not in edge_cache:
            n=max(1,int(np.ceil(np.max(model.lever@abs(q[a]-q[b]))/.01)))
            if n==1:edge_cache[key]=(np.zeros(WORDS,np.uint64),True)
            else:
                middle=q[a]+np.arange(1,n)[:,None]/n*(q[b]-q[a]);h,r,v=model.requirements(middle)
                req=h if mode=='h' else r;mask=1 if mode=='h' else 2
                edge_cache[key]=(np.bitwise_or.reduce(req,axis=0),bool(np.all((v&mask)!=0)))
        req,ok=edge_cache[key]
        return ok and not np.any(req&~kbits)

    for iteration in range(1,max_iterations+1):
        kbits=packed(known);allowed=valid&~np.any(bits&~kbits,axis=1)
        reached=np.zeros(len(q),bool);parent={0:None};queue=[];reached[0]=allowed[0]
        nw=int(pool['witness_size'])
        # Replay witness edges first. They are not admitted without the same
        # measured-displacement lattice and current-map checks as every PRM edge.
        if allowed[0]:
            for b in range(1,nw):
                if not allowed[b] or not edge(b-1,b,kbits):break
                reached[b]=True;parent[b]=b-1
            for a in np.flatnonzero(reached):heapq.heappush(queue,(float(np.linalg.norm(q[a]-model.goal_q)),int(a)))
        new_count=sum(int(a) not in projected for a in np.flatnonzero(reached))
        while queue:
            _,a=heapq.heappop(queue)
            if goals[a]:break
            if new_count>=2000:break
            adj=list(neighbors[a])
            if a<nw:
                if a:adj.append(a-1)
                if a+1<nw:adj.append(a+1)
            for b in adj:
                if reached[b] or not allowed[b]:continue
                if np.max(model.lever@abs(q[a]-q[b]))>.05 and not (a<nw and abs(int(a)-int(b))==1):continue
                if edge(a,b,kbits):
                    reached[b]=True;parent[int(b)]=int(a);heapq.heappush(queue,(float(np.linalg.norm(q[b]-model.goal_q)),int(b)))
                    new_count+=int(b) not in projected
        if certificate_sink is not None:certificate_sink.reachable(bits,reached,parent,edge_cache)
        if np.any(reached&goals):
            if certificate_sink is not None:certificate_sink.finish(prior,known)
            arrived=True;target=int(np.flatnonzero(reached&goals)[0]);chain=[]
            while target is not None:chain.append(target);target=parent[target]
            chain=chain[::-1];sequence.append(dict(iteration=iteration,target_chain=chain));break
        candidates=np.flatnonzero(reached);fresh=[int(i) for i in candidates if int(i) not in projected]
        # All newly connected viewpoints are evaluated. A minimum of 2,000
        # distinct poses is not asserted when the certified component is smaller.
        before=known.copy();added_records=[];counts=np.zeros(3,np.int64)
        def one(index):return index,model.observe(q[index],before.astype(np.uint8))
        with ThreadPoolExecutor(max_workers=6) as executor:
            for index,(free,occ,c) in executor.map(one,fresh):
                delta=np.flatnonzero(free&~known&~occupied);known|=free;occupied|=occ;counts+=c
                if len(delta):added_records.append(dict(index=index,new_cells=delta.tolist()))
        if certificate_sink is not None:certificate_sink.observed(q[fresh])
        projected.update(fresh);known&=~occupied
        if not model.retain_evidenced_mount:known&=~model.mask
        history.append(dict(iteration=iteration,sampled_nodes=len(q),geometrically_allowed=int(allowed.sum()),
            connected=int(reached.sum()),projected_new=len(fresh),projected_total=len(projected),known=int(known.sum()),
            new_cells=int((known&~before).sum()),removed_cells=int((before&~known).sum()),guard_counts=counts.tolist()))
        sequence.append(dict(iteration=iteration,viewpoints=added_records))
        save(dest/'history.json',history);print(variant,mode,history[-1],flush=True)
        if np.array_equal(known,before) and not fresh and not queue:break
        # A new known set can allow previously blocked edges and viewpoints.
    if not arrived:
        unknown=~known;kbits=packed(known);adjacent=set()
        for a in np.flatnonzero(reached):adjacent.update(int(b) for b in neighbors[a] if not reached[b])
        for b in adjacent:
            missing=np.unpackbits((bits[b]&~kbits).view(np.uint8),bitorder='little')[:replay.N].astype(bool)
            blocked.update(np.flatnonzero(missing).tolist())
    np.savez_compressed(dest/'closure.npz',known=known,occupied=occupied,reached=reached,boundary_cells=sorted(blocked))
    save(dest/'sequence.json',sequence)
    report=dict(variant=variant,distance=mode,arrived=arrived,conclusion='reachable_witness' if arrived else 'not_found_in_sampled_roadmap',
        iterations=len(history)+(1 if arrived else 0),samples_per_iteration=len(q),unique_samples=len(q),
        sample_rechecks=len(q)*(len(history)+(1 if arrived else 0)),projected_poses=len(projected),known_final=int(known.sum()),boundary_cells=len(blocked),
        positive_control=variant=='P1227',history=history,minimum_projected_2000_met=all(h['projected_new']>=2000 for h in history),
        retain_evidenced_mount_counterfactual=model.retain_evidenced_mount,
        limitation='Finite PRM is not an impossibility proof. G1 guarded model must pass native validation before interpreting negative closure results.',
        mask_cells=int(model.mask.sum()),r0_m=dict(zip(LINKS,model.r.tolist())))
    save(dest/'result.json',report);return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--variant',default='P1227');p.add_argument('--mode',choices=['h','r0'],default='h');p.add_argument('--retain-evidenced-mount-counterfactual',action='store_true');a=p.parse_args()
    folder=a.workspace/STUDY/('612_round14/p2_evidence_retained_counterfactual' if a.retain_evidenced_mount_counterfactual else '612_round14/p2')
    if a.retain_evidenced_mount_counterfactual:
        folder.mkdir(exist_ok=True,parents=True);shared=a.workspace/STUDY/'612_round14/p2/pool.npz'
        if shared.exists() and not (folder/'pool.npz').exists():(folder/'pool.npz').symlink_to(shared)
    model=Model(a.workspace,folder,a.retain_evidenced_mount_counterfactual);variants=model.variants();points=pool(model)
    print(run(model,points,a.variant,variants[a.variant],a.mode),flush=True)
