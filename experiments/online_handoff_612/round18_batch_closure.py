"""The native batch closure with reversible PRM adjacency; independent serial validation is mandatory."""
import argparse,heapq
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from round14_bootstrap import packed,WORDS
from oracle_path import LINKS
from round17_closure import source_inputs
from round18_protocol import stage,enabled
from audit_mount_envelope import replay
from run_round8_regression import STUDY,load,save

def run(model,pool,variant,prior,mode,max_iterations=30,shared_edge_cache=None,certificate_sink=None):
    dest=model.out/(variant+'_'+mode);dest.mkdir(exist_ok=True)
    if (dest/'result.json').exists():return load(dest/'result.json')
    q=pool['q'];bits=pool['hard' if mode=='h' else 'reserve'];valid=(pool['valid']&(1 if mode=='h' else 2))!=0
    tree=cKDTree(q);directed=tree.query(q,k=33)[1][:,1:]
    neighbors=[set(map(int,row)) for row in directed]
    for a,row in enumerate(directed):
        for b in row:neighbors[int(b)].add(a)
    neighbors=[sorted(row) for row in neighbors]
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


def execute(root):
    enabled('CARE_ROUND18_P2');model,variants,pool=source_inputs(root)
    original=root/STUDY/'612_round17/p2/greedy/Pdep/progress.json'
    prior=variants['P291'].copy();prior[load(original)['kept']]=True;variants['M56']=prior
    model.out=stage(root)/'p2/batch';model.out.mkdir(parents=True,exist_ok=True)
    for mode in ('h','r0'):
        cache={};file=root/STUDY/'612_round17/p2'/('edge_cache_'+mode+'.npz')
        if file.exists():
            with np.load(file) as z:
                cache={tuple(map(int,k)):(bits.copy(),bool(valid)) for k,bits,valid in zip(z['keys'],z['bits'],z['valid'])}
        for name in ('P1227','Pdep','Palpha0.75','M56'):
            run(model,pool,name,variants[name],mode,shared_edge_cache=cache)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('workspace',type=Path);execute(p.parse_args().workspace)
