"""Sequentially recheck observation-to-observation paths before exporting P2 witnesses."""
import argparse,heapq,os
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from round14_bootstrap import packed,WORDS
from round17_closure import source_inputs
from round18_protocol import stage,enabled
from run_round8_regression import STUDY,load,save


def run(root,custom=None,*,modes=('h','r0'),source_override=None,edge_cache_override=None):
    enabled('CARE_ROUND18_P2');model,variants,pool=source_inputs(root) if source_override is None else source_override;q=pool['q'];nw=int(pool['witness_size']);old=root/STUDY/'612_round17'
    directed=cKDTree(q).query(q,k=33)[1][:,1:]
    # PRM edges represent reversible geometric motions. The old directed kNN
    # table could lose a certified return route when starting from another view.
    neighbors=[set(map(int,row)) for row in directed]
    for a,row in enumerate(directed):
      for b in row:neighbors[int(b)].add(a)
    neighbors=[sorted(row) for row in neighbors]
    dest=stage(root)/('p2/uniform_paths' if custom else 'p2/paths');dest.mkdir(parents=True,exist_ok=True)
    if custom:variants.update(custom)
    serial_retry=True
    for name in (list(custom) if custom else ('P1227','Pdep','Palpha0.75','M56')):
      for mode in modes:
        output=dest/(name+'_'+mode);output.mkdir(exist_ok=True)
        if (output/'result.json').exists():continue
        original=root/STUDY/'612_round16/p2/closure/G1'/(name+'_'+mode)
        if name=='M56':
            greedy=old/'p2/greedy/Pdep';record=load(greedy/'progress.json')
            if not load(greedy/'polished.json')['finite_roadmap_inclusion_minimal']:raise ValueError('Unverified M')
            prior=variants['P291'].copy();prior[record['kept']]=True;variants['M56']=prior
            last=next(t for t in reversed(record['trials']) if t['removed'])
            original=greedy/'trials'/('%04d_cell%d_%s'%(last['index'],last['cell'],mode))

        if custom:original=stage(root)/'p2/uniform_batch'/(name+'_'+mode)
        sequence=load(original/'sequence.json');goals=[r['target_chain'][-1] for r in sequence if 'target_chain' in r]
        if not goals:
            if not custom:raise ValueError('No positive donor sequence')
            goals=[int(np.argmin(np.linalg.norm(q-model.goal_q,axis=1)))]
        target=goals[-1];bits=pool['hard' if mode=='h' else 'reserve'];valid=(pool['valid']&(1 if mode=='h' else 2))!=0
        cache={} if edge_cache_override is None else edge_cache_override[mode];file=old/'p2'/('edge_cache_'+mode+'.npz')
        if edge_cache_override is None and file.exists():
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
        complete_search={};allowed_cache={}
        def path(start,goal,known):
          kbits=packed(known)
          if serial_retry:
            if not valid[start] or not valid[goal] or np.any(bits[start]&~kbits) or np.any(bits[goal]&~kbits):return None
            map_identity=kbits.tobytes()
            if allowed_cache.get('identity')!=map_identity:
              allowed_cache.clear();allowed_cache.update(identity=map_identity,allowed=valid&~np.any(bits&~kbits,axis=1))
            allowed=allowed_cache['allowed']
          else:
            allowed=valid&~np.any(bits&~kbits,axis=1)
            if not allowed[start] or not allowed[goal]:return None
          identity=(int(start),kbits.tobytes())
          if serial_retry and complete_search.get('identity')==identity:
            parents=complete_search['parents']
            if goal not in parents:return None
            chain=[];a=goal
            while a is not None:chain.append(a);a=parents[a]
            return chain[::-1]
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
          # Only a fully exhausted graph search certifies this component.
          # Reuse it for other deferred views of the exact same map/start.
          if serial_retry:complete_search.clear();complete_search.update(identity=identity,parents=parents)
          return None
        known=variants[name].copy();occupied=np.zeros(len(known),bool)
        for _ in range(15):
          f,o,_=model.observe(q[0],known.astype(np.uint8));new=(known|f)&~(occupied|o);occupied|=o
          if np.array_equal(new,known):break
          known=new
        nodes=[0];current=0;views=[];maps=[known.copy()];map_ids=[0];failed=None;arrived=False
        candidates=[int(v['index']) for entry in sequence for v in entry.get('viewpoints',[])]
        resumed_from=None
        previous=old/'p2/paths'/(name+'_'+mode)
        if False:
          prior_result=load(previous/'result.json')
          if not prior_result['arrived']:
            with np.load(previous/'path.npz') as saved:
              nodes=saved['source_indices'].tolist();map_ids=saved['map_ids'].tolist();maps=list(saved['known'].copy())
            views=prior_result['viewpoints'];current=int(nodes[-1])
            for i,view in enumerate(views):
              _,o,_=model.observe(q[view['index']],maps[i].astype(np.uint8));occupied|=o
            known=maps[-1].copy();resumed_from=str(previous)
            if np.any(known&occupied):raise ValueError('Resumed prefix disagrees with occupied history')
            visited={int(v['index']) for v in views};candidates=[x for x in candidates if x not in visited]
        pending=list(dict.fromkeys(candidates));passes=0;attempted=0
        def schedule():
          nonlocal pending,passes
          if not serial_retry:
            yield from enumerate(candidates+[target]);return
          # A donor batch proves reachability before its simultaneous updates.
          # Serial OCC discoveries can invalidate its original ordering. Try
          # other actually connected views, then revisit blocked views only
          # after a successful observation; never teleport to a donor pose.
          while pending:
            passes+=1;changed=False;deferred=[]
            for index in pending:
              before=len(views)
              yield attempted,index
              if len(views)>before:changed=True
              else:deferred.append(index)
            pending=deferred
            if not changed:break
          yield attempted,target
        for number,index in schedule():
          attempted+=1
          if serial_retry and (not valid[current] or np.any(bits[current]&~packed(known))):
            failed=dict(reason='current_pose_invalidated_by_sequential_observation',index=int(current));break
          direct=path(current,target,known)
          if direct is not None:
            nodes.extend(direct[1:]);map_ids.extend([len(maps)-1]*(len(direct)-1));arrived=True;break
          if index==target:failed=dict(reason='goal_not_connected_after_sequential_observations');break
          if serial_retry:
            chain=path(current,index,known)
            if chain is None:continue
          f,o,c=model.observe(q[index],known.astype(np.uint8))
          if not np.any(f&~known) and not np.any(o&~occupied):continue
          if not serial_retry:chain=path(current,index,known)
          if chain is None:
            failed=dict(reason='donor_batch_view_not_reachable_in_sequential_map',index=index,position=number);break
          nodes.extend(chain[1:]);map_ids.extend([len(maps)-1]*(len(chain)-1));current=index
          added=np.flatnonzero(f&~known);occupied|=o;known=(known|f)&~occupied
          maps.append(known.copy());views.append(dict(index=index,path_end_node=len(nodes)-1,new_cells=added.tolist(),known=int(known.sum())))
          
          if len(views)%100==0:print(name,mode,'sequential views',len(views),'known',int(known.sum()),flush=True)
        positions=q[nodes];length=float(np.linalg.norm(np.diff(positions,axis=0),axis=1).sum())
        np.savez_compressed(output/'path.npz',q=positions,source_indices=nodes,map_ids=map_ids,known=np.stack(maps))
        save(output/'result.json',dict(variant=name,mode=mode,arrived=arrived,failed=failed,viewpoints=views,
             serial_retry=serial_retry,passes=passes,attempted_views=attempted,resumed_from=resumed_from,
             configurations=len(nodes),joint_length_rad=length,geometry='Exact native nodes and1cm material-displacement edges; sequential maps',
             timing_certified=False,scope='Static h/r0 P2 witness. Production speed-dependent signing still requires temporal parameterization and final checks.'))

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
