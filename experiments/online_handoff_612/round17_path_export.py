"""Sequentially recheck observation-to-observation paths before exporting P2 witnesses."""
import argparse,heapq
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from round14_bootstrap import packed,WORDS
from round17_closure import source_inputs
from round17_protocol import stage,enabled
from run_round8_regression import STUDY,load,save


def run(root):
    enabled('CARE_ROUND17_P2');model,variants,pool=source_inputs(root);q=pool['q'];nw=int(pool['witness_size'])
    neighbors=cKDTree(q).query(q,k=33)[1][:,1:];dest=stage(root)/'p2/paths';dest.mkdir(exist_ok=True)
    for name in ('P1227','Pdep','Palpha0.75','M56'):
      for mode in ('h','r0'):
        output=dest/(name+'_'+mode);output.mkdir(exist_ok=True)
        if (output/'result.json').exists():continue
        original=root/STUDY/'612_round16/p2/closure/G1'/(name+'_'+mode)
        if name=='M56':
            greedy=stage(root)/'p2/greedy/Pdep';record=load(greedy/'progress.json')
            if not load(greedy/'polished.json')['finite_roadmap_inclusion_minimal']:raise ValueError('Unverified M')
            prior=variants['P291'].copy();prior[record['kept']]=True;variants['M56']=prior
            last=next(t for t in reversed(record['trials']) if t['removed'])
            original=greedy/'trials'/('%04d_cell%d_%s'%(last['index'],last['cell'],mode))

        sequence=load(original/'sequence.json');goals=[r['target_chain'][-1] for r in sequence if 'target_chain' in r]
        if not goals:raise ValueError('No positive donor sequence')
        target=goals[-1];bits=pool['hard' if mode=='h' else 'reserve'];valid=(pool['valid']&(1 if mode=='h' else 2))!=0
        cache={};file=stage(root)/'p2'/('edge_cache_'+mode+'.npz')
        if file.exists():
          with np.load(file) as z:
            for key,b,ok in zip(z['keys'],z['bits'],z['valid']):cache[tuple(map(int,key))]=(b.copy(),bool(ok))
        def edge(a,b,kbits):
          key=tuple(sorted((int(a),int(b))))
          if key not in cache:
            n=max(1,int(np.ceil(np.max(model.lever@abs(q[a]-q[b]))/.01)))
            if n==1:cache[key]=(np.zeros(WORDS,np.uint64),True)
            else:
              mid=q[a]+np.arange(1,n)[:,None]/n*(q[b]-q[a]);h,r,v=model.requirements(mid)
              cache[key]=(np.bitwise_or.reduce(h if mode=='h' else r,axis=0),bool(np.all((v&(1 if mode=='h' else 2))!=0)))
          req,ok=cache[key];return ok and not np.any(req&~kbits)
        def path(start,goal,known):
          kbits=packed(known);allowed=valid&~np.any(bits&~kbits,axis=1)
          if not allowed[start] or not allowed[goal]:return None
          parents={int(start):None};queue=[(float(np.linalg.norm(q[start]-q[goal])),int(start))]
          while queue:
            _,a=heapq.heappop(queue)
            if a==goal:
              chain=[]
              while a is not None:chain.append(a);a=parents[a]
              return chain[::-1]
            adjacent=list(neighbors[a])
            if a<nw:
              if a:adjacent.append(a-1)
              if a+1<nw:adjacent.append(a+1)
            for b in adjacent:
              b=int(b)
              if b in parents or not allowed[b]:continue
              if np.max(model.lever@abs(q[a]-q[b]))>.05 and not(a<nw and abs(a-b)==1):continue
              if edge(a,b,kbits):parents[b]=a;heapq.heappush(queue,(float(np.linalg.norm(q[b]-q[goal])),b))
          return None
        known=variants[name].copy();occupied=np.zeros(len(known),bool)
        for _ in range(15):
          f,o,_=model.observe(q[0],known.astype(np.uint8));new=(known|f)&~(occupied|o);occupied|=o
          if np.array_equal(new,known):break
          known=new
        nodes=[0];current=0;views=[];maps=[known.copy()];map_ids=[0];failed=None;arrived=False
        candidates=[int(v['index']) for entry in sequence for v in entry.get('viewpoints',[])]
        for number,index in enumerate(candidates+[target]):
          direct=path(current,target,known)
          if direct is not None:
            nodes.extend(direct[1:]);map_ids.extend([len(maps)-1]*(len(direct)-1));arrived=True;break
          if index==target:failed=dict(reason='goal_not_connected_after_sequential_observations');break
          f,o,c=model.observe(q[index],known.astype(np.uint8))
          if not np.any(f&~known) and not np.any(o&~occupied):continue
          chain=path(current,index,known)
          if chain is None:
            failed=dict(reason='donor_batch_view_not_reachable_in_sequential_map',index=index,position=number);break
          nodes.extend(chain[1:]);map_ids.extend([len(maps)-1]*(len(chain)-1));current=index
          added=np.flatnonzero(f&~known);occupied|=o;known=(known|f)&~occupied
          maps.append(known.copy());views.append(dict(index=index,path_end_node=len(nodes)-1,new_cells=added.tolist(),known=int(known.sum())))
          print(name,mode,'sequential views',len(views),'known',int(known.sum()),flush=True)
        positions=q[nodes];length=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum())
        np.savez_compressed(output/'path.npz',q=positions,source_indices=nodes,map_ids=map_ids,known=np.stack(maps))
        save(output/'result.json',dict(variant=name,mode=mode,arrived=arrived,failed=failed,viewpoints=views,
             configurations=len(nodes),joint_length_rad=length,geometry='Exact native nodes and1cm material-displacement edges; sequential maps',
             timing_certified=False,scope='Static h/r0 P2 witness. Production speed-dependent signing still requires temporal parameterization and final checks.'))

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
