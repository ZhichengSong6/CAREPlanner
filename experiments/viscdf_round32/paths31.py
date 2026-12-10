"""Offline route diagnostics only; never consumed by any online planner.

Learning sign is tested at <=1 degree joint L1 spacing. Physical geometry and
primitive occupancy receive interval lower-bound certificates. No continuous
neural certificate is asserted. Test records are private and sealed.
"""
import argparse,collections,ctypes as ct,heapq,signal,subprocess,sys,zipfile
from common31 import *
import numpy as np
from diagnostic_geometry30 import Geometry,merged_cubes
BASE=OUT/'P1/search';CFG=BASE/'registration.json'
class Expired(Exception):pass
class Clock:
    def __init__(self,seconds):self.start=time.monotonic_ns();self.limit=seconds;self.next_check=0.
    def elapsed(self):
        now=time.monotonic_ns();pauses=[];p=OUT/'HOST/pause_intervals.jsonl'
        if p.exists():
            for l in p.read_text().splitlines():
                r=json.loads(l);a=max(self.start,r['began_mono_ns']);b=min(now,r.get('resumed_mono_ns',now))
                if b>a:pauses.append((a,b))
        merged=[]
        for a,b in sorted(pauses):
            if merged and a<=merged[-1][1]:merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
            else:merged.append((a,b))
        return (now-self.start-sum(b-a for a,b in merged))/1e9
    def check(self):
        now=time.monotonic()
        if now<self.next_check:return
        self.next_check=now+.05
        if self.elapsed()>=self.limit:raise Expired()
class Checker:
    def __init__(self,g,scene,clock):
        self.g=g;self.m=g.mesh;self.clock=clock;self.limits=self.m.oracle.limits
        boxes=np.asarray([[*b['center_m'],*b['size_m']]for b in scene['obstacles']],float).reshape(-1,6)
        self.idx,self.xyz=g.cells(boxes);self.voxel=merged_cubes(self.idx)
        self.move=np.flatnonzero(self.m.owners>0)
        self.handles=(ct.c_void_p*len(self.move))(*(self.m.parts[j][2]for j in self.move));self.owners=np.ascontiguousarray(self.m.owners[self.move]);self.cache=collections.OrderedDict();self.fullcache=collections.OrderedDict();self.edgecache={};self.calls=0;self.fullcalls=0;self.minimum=1e9
        self.levers=np.vstack((np.repeat(self.m.body_levers[self.move],len(self.voxel),axis=0),self.m.internal_levers))
        self.threshold=np.r_[np.zeros(len(self.move)*len(self.voxel)),np.full(len(self.m.internal_levers),.001)]
        g.lib.d1_link_name.argtypes=[ct.c_int];g.lib.d1_link_name.restype=ct.c_char_p;g.lib.d1_collision_name.argtypes=[ct.c_int];g.lib.d1_collision_name.restype=ct.c_char_p
    def limitcache(self,c):
        while len(c)>12000:c.popitem(last=False)
    def metric(self,q):
        self.clock.check();q=np.ascontiguousarray(q,float);k=q.tobytes()
        if k not in self.cache:self.cache[k]=self.g.gcdf(q,self.xyz);self.calls+=1;self.limitcache(self.cache)
        return self.cache[k]
    def valid(self,q):
        return bool(np.isfinite(q).all()and np.all(q>=self.limits[:,0])and np.all(q<=self.limits[:,1])and self.metric(q)['accepted'])
    def physical(self,q):
        self.clock.check();q=np.ascontiguousarray(q,float);k=q.tobytes()
        if k not in self.fullcache:
            body=self.m.body(q);env=np.empty(len(self.move)*len(self.voxel));internal=np.empty(len(self.m.internal_levers))
            n=self.m.lib.scene_constraints(self.handles,np.ascontiguousarray(body[self.move]),len(self.move),self.owners,self.voxel,len(self.voxel),1,env)
            n2=self.m.lib.scene_constraints(self.m.handles,body,len(self.m.parts),self.m.owners,self.voxel,0,6,internal)
            if n!=len(env)or n2!=len(internal):raise RuntimeError('Actual mesh constraint order mismatch')
            self.fullcache[k]=np.r_[env,internal];self.fullcalls+=1;self.limitcache(self.fullcache)
        return self.fullcache[k]
    def sampled(self,a,b):
        k=(np.asarray(a).tobytes(),np.asarray(b).tobytes())
        if k in self.edgecache:return self.edgecache[k]
        steps=max(1,int(np.ceil(abs(b-a).sum()/(np.pi/180))))
        ok=all(self.valid(q)for q in np.linspace(a,b,steps+1));self.edgecache[k]=ok;self.edgecache[k[::-1]]=ok;return ok
    def certify(self,a,b):
        points={};remaining=[50000]
        def add(t,q):
            if not self.valid(q):return False
            d=self.physical(q)
            if np.any(d<=self.threshold):return False
            points[t]=(q,self.metric(q),d);return True
        if not add(0.,a)or not add(1.,b):return None
        def rec(lo,hi,depth):
            qa,ma,da=points[lo];qb,mb,db=points[hi];delta=np.ascontiguousarray(abs(qb-qa))
            primitive_lower=min(ma['occupied_volume_clearance_m'],mb['occupied_volume_clearance_m'])-self.g.lib.d1_displacement(delta)/2
            physical_lower=np.minimum(da,db)-self.levers@delta/2
            if delta.sum()<=np.pi/180 and primitive_lower>=0 and np.all(physical_lower>self.threshold):return True
            if depth>=24 or remaining[0]<=0:return False
            remaining[0]-=1;mid=(lo+hi)/2
            return add(mid,(qa+qb)/2)and rec(lo,mid,depth+1)and rec(mid,hi,depth+1)
        return np.asarray([points[t][0]for t in sorted(points)])if rec(0.,1.,0)else None
    def path(self,waypoints):
        full=[]
        for a,b in zip(waypoints[:-1],waypoints[1:]):
            e=self.certify(a,b)
            if e is None:self.edgecache[(a.tobytes(),b.tobytes())]=False;self.edgecache[(b.tobytes(),a.tobytes())]=False;return None
            full.extend(e[:-1])
        return np.asarray(full+[waypoints[-1]])
    def summary(self,path):
        best=None;learned=[];physical=1e9;metric=1e9;lower=1e9
        for q in path:
            r=self.metric(q);d=r['occupied_volume_clearance_m']
            if d<metric:metric=d;best=r['witness']
            if r['learned_min']is not None:learned.append(r['learned_min'])
            physical=min(physical,float((self.physical(q)-self.threshold).min()))
        for a,b in zip(path[:-1],path[1:]):
            delta=np.ascontiguousarray(abs(b-a));lower=min(lower,min(self.metric(a)['occupied_volume_clearance_m'],self.metric(b)['occupied_volume_clearance_m'])-self.g.lib.d1_displacement(delta)/2)
        best=dict(best);best['link']=self.g.lib.d1_link_name(best['primitive_index']).decode();best['collision']=self.g.lib.d1_collision_name(best['primitive_index']).decode()
        return dict(minimum_primitive_node_clearance_m=metric,minimum_primitive_continuous_lower_bound_m=lower,minimum_physical_node_slack_m=physical,learned_min=min(learned)if learned else None,bottleneck=best,knots=len(path),maximum_joint_L1_step_rad=float(abs(np.diff(path,axis=0)).sum(axis=1).max()))
def subsample(path,step=.10):
    out=[path[0]]
    for q in path[1:]:
        if np.linalg.norm(q-out[-1])>=step:out.append(q)
    if not np.array_equal(out[-1],path[-1]):out.append(path[-1])
    return np.array(out)
def sample(rng,c,witness,goal):
    x=rng.rand()
    if x<.2:return goal.copy()
    if x<.5:return np.clip(witness[rng.randint(len(witness))]+rng.normal(0,.08,7),c.limits[:,0],c.limits[:,1])
    return rng.uniform(c.limits[:,0],c.limits[:,1])
def trace(tree,i):
    p=[];nodes,parents=tree
    while i>=0:p.append(nodes[i]);i=parents[i]
    return p[::-1]
def rrt(c,witness,rng,progress):
    # Retained geometry witness can initialize valid prefixes only. It is never
    # an online input, nor accepted without all present guards/certificates.
    trees=[([witness[0]],[-1]),([witness[-1]],[-1])]
    for side,w in enumerate((witness,witness[::-1])):
        for q in w[1:]:
            if not c.sampled(trees[side][0][-1],q):break
            trees[side][1].append(len(trees[side][0])-1);trees[side][0].append(q)
    def extend(tree,target):
        nodes,parents=tree;i=int(np.linalg.norm(np.asarray(nodes)-target,axis=1).argmin());delta=target-nodes[i];dist=np.linalg.norm(delta)
        if dist<1e-12:return i,True
        q=nodes[i]+delta*min(1.,.25/dist)
        if not c.sampled(nodes[i],q):return None,False
        nodes.append(q);parents.append(i);return len(nodes)-1,dist<=.25
    iteration=0
    while True:
        c.clock.check();side=iteration%2;target=sample(rng,c,witness,trees[1-side][0][-1]);i,_=extend(trees[side],target);iteration+=1
        if iteration%100==0:progress(iteration,len(trees[0][0])+len(trees[1][0]))
        if i is None:continue
        target=trees[side][0][i]
        for _ in range(40):
            j,reached=extend(trees[1-side],target)
            if j is None:break
            if reached:
                p=trace(trees[side],i)+trace(trees[1-side],j)[::-1]
                if side:p=p[::-1]
                result=c.path(p)
                if result is not None:return result,iteration
                # A failed exact edge marks proposals unusable on subsequent
                # searches. Reset trees to endpoints to avoid invalid ancestry.
                trees=[([witness[0]],[-1]),([witness[-1]],[-1])];break

def prm(c,witness,rng,progress):
    nodes=[witness[0],witness[-1]];adj=[{},{}];blocked=set();iterations=0
    def connect(new):
        nodes.append(new);adj.append({});i=len(nodes)-1
        if i<1:return
        distances=np.linalg.norm(np.asarray(nodes[:-1])-new,axis=1);js=np.argsort(distances,kind='stable')[:min(12,i)];ds=distances[js]
        for d,j in zip(np.atleast_1d(ds),np.atleast_1d(js)):
            if d<=.65 and c.sampled(nodes[int(j)],new):adj[i][int(j)]=float(d);adj[int(j)][i]=float(d)
    def shortest():
        queue=[(0.,0)];dist={0:0.};parents={}
        while queue:
            d,i=heapq.heappop(queue)
            if i==1:
                out=[1]
                while out[-1]!=0:out.append(parents[out[-1]])
                return out[::-1]
            if d!=dist[i]:continue
            for j,w in adj[i].items():
                if (i,j)in blocked:continue
                nd=d+w
                if nd<dist.get(j,float('inf')):dist[j]=nd;parents[j]=i;heapq.heappush(queue,(nd,j))
        return None
    if c.sampled(nodes[0],nodes[1]):adj[0][1]=adj[1][0]=float(np.linalg.norm(nodes[0]-nodes[1]))
    proposals=list(witness[1:-1])
    while True:
        c.clock.check();q=proposals.pop(0)if proposals else sample(rng,c,witness,witness[-1]);iterations+=1
        if c.valid(q):connect(q)
        if iterations%20==0:
            progress(iterations,len(nodes));route=shortest()
            if route:
                pieces=[];bad=False
                for i,j in zip(route[:-1],route[1:]):
                    e=c.certify(nodes[i],nodes[j])
                    if e is None:blocked.add((i,j));blocked.add((j,i));bad=True;break
                    pieces.extend(e[:-1])
                if not bad:return np.asarray(pieces+[nodes[route[-1]]]),iterations

def register():
    config=dict(wall_ns=time.time_ns(),methods=['RRT-Connect','PRM'],seeds=[202612093101,202612093102],active_seconds_per_method_seed_scene=3600,dev_scenes=[19,26,39],test_scenes='Only10 previously unresolved native-guard witnesses; resolved names private',max_joint_L1_step_rad=float(np.pi/180),primitive_clearance_m=0.,learned_sign_min=0.,physical_environment_m=0.,physical_internal_m=.001,proposal=dict(uniform=.5,retained_witness_jitter=.3,opposite_goal=.2,jitter_std_rad=.08,witness_spacing_rad=.10,rrt_step_rad=.25,prm_k=12,prm_radius_rad=.65),scope='Geometry-only diagnostic; all frozen native guards incl occupied ground. Stored GEN witness is only a proposal bias. No path is fed online.',no_test_detail_design=True,continuous_learned_certificate=False,source_sha256=sha(__file__),geometry_source_sha256=sha(Path(__file__).with_name('d1_geometry30.cpp')))
    if CFG.exists():
        old=json.loads(CFG.read_text());assert all(old[k]==v for k,v in config.items()if k!='wall_ns'),'Frozen search configuration changed'
    else:save(CFG,config)
    print('P1_SEARCH_REGISTERED',sha(CFG),flush=True)
def job(scene_id,method,seed_index):
    config=json.loads(CFG.read_text());overlay=BASE/'implementation_erratum.json';allowed=[config['source_sha256']]
    if overlay.exists():
        correction=json.loads(overlay.read_text());assert correction['original_source_sha256']==config['source_sha256'];allowed.append(correction['corrected_source_sha256'])
    assert sha(__file__)in allowed;assert sha(Path(__file__).with_name('d1_geometry30.cpp'))==config['geometry_source_sha256'];scratch()
    scenes=json.loads((R29/'GEN/final_manifest.json').read_text())['scenes'];scene=next(s for s in scenes if s['index']==scene_id)
    folder=BASE/('development'if scene['split']=='development'else'sealed_test');folder.mkdir(parents=True,exist_ok=True)
    if scene['split']=='test':os.chmod(folder,0o700)
    stem='%02d_%s_s%d'%(scene_id,method,seed_index);target=folder/(stem+'.json')
    if target.exists():raise RuntimeError('Never repeat a completed diagnostic search')
    seed=config['seeds'][seed_index]%2**32;clock=Clock(config['active_seconds_per_method_seed_scene']);g=Geometry();c=Checker(g,scene,clock)
    with np.load(scene['native50_path_file'])as z:witness=subsample(z['q'])
    result=dict(index=scene_id,category=scene['category'],split=scene['split'],method=method,seed_index=seed_index,seed=int(seed),status='未定',source_path_sha256=sha(scene['native50_path_file']),wall_began_ns=time.time_ns())
    def progress(iterations,nodes):
        save(folder/(stem+'_progress.json'),dict(wall_ns=time.time_ns(),active_s=clock.elapsed(),iterations=iterations,nodes=nodes,metric_calls=c.calls,physical_calls=c.fullcalls,pid=os.getpid()))
    try:
        if not c.valid(witness[0])or not c.valid(witness[-1]):result.update(reason='Endpoint fails full native guard; existing endpoint evidence retained')
        else:
            path,iterations=(rrt if method=='RRT-Connect'else prm)(c,witness,np.random.RandomState(seed),progress)
            # Reserve no extra search budget: certificate evaluation also counts.
            details=c.summary(path);p=folder/(stem+'.npz');np.savez_compressed(p,q=path);result.update(status='有路',path_file=str(p),path_sha256=sha(p),iterations=iterations,**details)
    except Expired:result.update(reason='Registered3600 active-wall seconds exhausted; no infeasibility claim')
    result.update(active_s=clock.elapsed(),wall_ended_ns=time.time_ns(),metric_calls=c.calls,physical_calls=c.fullcalls);save(target,result)
    print('P1_DEV_RESULT'if scene['split']=='development'else'P1_SEALED_TEST_SEARCH_COMPLETED',scene_id if scene['split']=='development'else'',result['status']if scene['split']=='development'else'',flush=True)
    return result
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=['register','job']);a.add_argument('--scene',type=int);a.add_argument('--method',choices=['RRT-Connect','PRM']);a.add_argument('--seed-index',type=int,choices=[0,1]);v=a.parse_args()
    register()if v.action=='register'else job(v.scene,v.method,v.seed_index)
