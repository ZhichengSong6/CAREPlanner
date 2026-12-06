"""Fixed-seed fully-known feasibility generation, never task policy tuning.

40 scene seeds/category/case/split assignments are frozen before geometry search.
Native actual collision STLs are checked by FCL; fixed adjacent parts are exempt
from self contact in the same way as the retained nonadjacent mesh checker.
"""
import ctypes as ct,fcntl,json,math,shlex,subprocess,sys,time
from xml.etree import ElementTree as ET
import numpy as np
from round24_common import *
sys.path.append(str(WORKTREE/'experiments/viscdf_round23'))
SEED=202612052440

def design():
    rng=np.random.RandomState(SEED%(2**32));split=rng.permutation(40);dev=set(split[:10]);rows=[]
    for i in range(40):rows.append(dict(index=i,seed=int(rng.randint(0,2**31-1)),category=['no_workspace_obstacle','nonblocking','detour','narrow_channel'][i%4],case='%03d'%int(rng.randint(0,30)),split='development' if i in dev else 'test'))
    path=OUT/'GEN/design.json';value=dict(seed=SEED,rows=rows,development=10,test=30,split_frozen_before_geometry_or_load=True,test_policy_tuning_forbidden=True)
    if path.exists():
        if json.loads(path.read_text())!=value:raise RuntimeError('Never change scene design')
    else:save(path,value)
    return rows

class Geometry:
    def __init__(self):
        from a1_oracle import Oracle,origin
        self.oracle=Oracle();self.urdf=F0_SOURCE/'src/arm_description/urdf/Arm.urdf';tree=ET.parse(self.urdf).getroot()
        source=Path(__file__).with_name('scene_geometry.cpp');binary=TMP/('scene_geometry_'+sha(source)[:16]+'.so')
        if not binary.exists():
            flags=shlex.split(subprocess.check_output(['pkg-config','--cflags','--libs','fcl'],text=True));subprocess.run(['c++','-std=c++14','-O3','-shared','-fPIC',str(source),'-lassimp','-o',str(binary),*flags],check=True)
        self.lib=ct.CDLL(str(binary));a=np.ctypeslib.ndpointer(np.float64,flags='C_CONTIGUOUS');i=np.ctypeslib.ndpointer(np.int32,flags='C_CONTIGUOUS')
        self.lib.mesh_load.argtypes=[ct.c_char_p,a];self.lib.mesh_load.restype=ct.c_void_p;self.lib.scene_radius.argtypes=[ct.c_void_p];self.lib.scene_radius.restype=ct.c_double
        self.lib.scene_clearance.argtypes=[ct.POINTER(ct.c_void_p),a,ct.c_int,i,a,ct.c_int,a]
        self.lib.scene_bounds.argtypes=[ct.c_void_p,a]
        self.lib.scene_constraints.argtypes=[ct.POINTER(ct.c_void_p),a,ct.c_int,i,a,ct.c_int,ct.c_int,a];self.lib.scene_constraints.restype=ct.c_int
        self.parts=[];owners=[];reach=0.;levers=[];active=[]
        for link in tree.findall('link'):
            for collision in link.findall('collision'):
                mesh=collision.find('geometry/mesh')
                if mesh is None:raise RuntimeError('Unsupported actual Gazebo collision geometry')
                prefix='package://arm_description/';name=mesh.get('filename')
                if not name.startswith(prefix):raise RuntimeError(name)
                file=F0_SOURCE/'src/arm_description'/name[len(prefix):];scale=np.fromstring(mesh.get('scale','1 1 1'),sep=' ');handle=self.lib.mesh_load(str(file).encode(),np.ascontiguousarray(scale))
                if not handle:raise RuntimeError('Cannot load actual collision mesh')
                off=origin(collision.find('origin'));chain=self.oracle.chain(link.get('name'));owner=sum(j.get('type')!='fixed' for j in chain)
                owners.append(owner);self.parts.append((link.get('name'),off,handle,file));bound=sum(np.linalg.norm(origin(j.find('origin'))[:3,3]) for j in chain)+np.linalg.norm(off[:3,3])+self.lib.scene_radius(handle);reach=max(reach,bound)
                bounds=np.empty(6);self.lib.scene_bounds(handle,bounds)
                from itertools import product
                bbox_radius=max(np.linalg.norm(v)for v in product(*zip(bounds[:3],bounds[3:])))
                lever=np.zeros(7);membership=np.zeros(7,bool)
                for position,joint in enumerate(chain):
                    if joint.get('name')not in JOINTS:continue
                    j=JOINTS.index(joint.get('name'));membership[j]=True
                    lever[j]=bbox_radius+np.linalg.norm(off[:3,3])+sum(np.linalg.norm(origin(t.find('origin'))[:3,3])for t in chain[position+1:])
                levers.append(lever);active.append(membership)
                print('GEN loaded actual collision mesh',link.get('name'),flush=True)
        self.owners=np.asarray(owners,np.int32);self.handles=(ct.c_void_p*len(self.parts))(*(p[2] for p in self.parts));self.reach=reach;self.binary=binary
        self.body_levers=np.array(levers);self.active=np.array(active)
        self.pairs=[(i,j)for i in range(len(self.parts))for j in range(i+1,len(self.parts))if abs(owners[i]-owners[j])>1]
        self.internal_levers=np.array([np.where(self.active[i]&self.active[j],0.,self.body_levers[i]+self.body_levers[j])for i,j in self.pairs]+[self.body_levers[i]for i in range(len(self.parts))if owners[i]>0])
        self.internal_cache={};self.environment_cache={}
    def body(self,q):
        frames=self.oracle.transforms(np.asarray(q)[None]);return np.ascontiguousarray(np.stack([frames[l][0]@off for l,off,_,_ in self.parts]))
    def clearance(self,q,boxes):
        if np.any(q<self.oracle.limits[:,0]) or np.any(q>self.oracle.limits[:,1]):return np.array([0.,0.,0.])
        values=self.constraint_values(q,boxes);n=len(self.parts)*len(boxes);s=len(self.pairs)
        return np.array([values[:n].min()if n else 1e6,values[n:n+s].min()if s else 1e6,values[n+s:].min()if len(values)>n+s else 1e6])
    def constraint_values(self,q,boxes):
        q=np.ascontiguousarray(q,float);b=np.ascontiguousarray(boxes,float).reshape(-1,6);key=q.tobytes();body=None
        if q.shape!=(7,)or not np.isfinite(q).all()or np.any(q<self.oracle.limits[:,0])or np.any(q>self.oracle.limits[:,1]):return np.zeros(len(self.parts)*len(b)+len(self.internal_levers))
        if key not in self.internal_cache:
            body=self.body(q);out=np.empty(len(self.internal_levers));count=self.lib.scene_constraints(self.handles,body,len(self.parts),self.owners,b,0,6,out)
            if count!=len(out):raise RuntimeError('Native internal constraint order changed')
            self.internal_cache[key]=out
        if not len(b):return self.internal_cache[key]
        ekey=(key,b.tobytes())
        if ekey not in self.environment_cache:
            if body is None:body=self.body(q)
            out=np.empty(len(self.parts)*len(b));count=self.lib.scene_constraints(self.handles,body,len(self.parts),self.owners,b,len(b),1,out)
            if count!=len(out):raise RuntimeError('Native environment constraint order changed')
            self.environment_cache[ekey]=out
        return np.r_[self.environment_cache[ekey],self.internal_cache[key]]
    def edge(self,a,b,boxes):
        if hasattr(self,'internal_levers'):
            levers=np.vstack((np.repeat(self.body_levers,len(boxes),axis=0),self.internal_levers))
            points={0.:(a,self.constraint_values(a,boxes)),1.:(b,self.constraint_values(b,boxes))};budget=[20000]
            def refine(lo,hi,depth=0):
                qa,da=points[lo];qb,db=points[hi]
                if np.any(da<=.001)or np.any(db<=.001):return False
                delta=abs(qb-qa);pad=levers@delta
                if delta.sum()<=.025 and np.all(np.minimum(da,db)>.001+pad/2):return True
                if depth>=24 or budget[0]<=0:return False
                mid=(lo+hi)/2;q=(qa+qb)/2;points[mid]=(q,self.constraint_values(q,boxes));budget[0]-=1
                return refine(lo,mid,depth+1)and refine(mid,hi,depth+1)
            if not refine(0.,1.):return None
            return np.asarray([points[t][0]for t in sorted(points)])
        # End-point Lipschitz bounds certify every continuous joint interval.
        # Refine close clearances rather than confusing a coarse proof failure
        # with a physical collision. The geometry threshold remains1mm.
        points={0.:(a,self.clearance(a,boxes)),1.:(b,self.clearance(b,boxes))};budget=[20000]
        def certify(lo,hi,depth=0):
            qa,da=points[lo];qb,db=points[hi]
            if np.any(da<=.001) or np.any(db<=.001):return False
            l1=float(np.abs(qb-qa).sum());pad=self.reach*l1
            if l1<=.025 and min(da[0],db[0])>.001+pad/2 and min(da[1],db[1])>.001+pad and min(da[2],db[2])>.001+pad/2:return True
            if depth>=24 or budget[0]<=0:return False
            mid=(lo+hi)/2;q=(qa+qb)/2;points[mid]=(q,self.clearance(q,boxes));budget[0]-=1
            return certify(lo,mid,depth+1) and certify(mid,hi,depth+1)
        if not certify(0.,1.):return None
        return np.asarray([points[t][0] for t in sorted(points)])

    def direct_collision(self,a,b,boxes):
        # Positive FCL intersection evidence for the "requires detour" label.
        for q in np.linspace(a,b,257):
            d=float(self.clearance(q,boxes)[0])
            if d<=0.:return dict(q=q.tolist(),environment_clearance_m=d)
        return None

def plan(g,q0,qgoal,boxes,rng,budget=2500):
    edge=g.edge(q0,qgoal,boxes)
    if edge is not None:return edge,'direct_joint_path'
    trees=[([q0.copy()],[-1]),([qgoal.copy()],[-1])]
    certificates={(q0.tobytes(),qgoal.tobytes()):None}
    def key(a,b):return (a.tobytes(),b.tobytes())
    def certificate(a,b):
        k=key(a,b)
        if k not in certificates:certificates[k]=g.edge(a,b,boxes)
        return certificates[k]
    def proposed(a,b):
        k=key(a,b)
        if k in certificates:return certificates[k]is not None
        # This only proposes RRT edges. It cannot certify or publish a path.
        steps=max(1,int(np.ceil(abs(b-a).sum()/.05)))
        return all(np.min(g.clearance(q,boxes))>.001 for q in np.linspace(a,b,steps+1))
    def usable(tree,index):
        nodes,parents=tree
        while parents[index]>=0:
            parent=parents[index];k=key(nodes[parent],nodes[index])
            if k in certificates and certificates[k]is None:return False
            index=parent
        return True
    def trace(t,i):
        nodes,parents=t;p=[]
        while i>=0:p.append(nodes[i]);i=parents[i]
        return p[::-1]
    for k in range(budget):
        side=k%2;nodes,parents=trees[side];other,oparents=trees[1-side]
        valid=[i for i in range(len(nodes))if usable(trees[side],i)];opposite=[i for i in range(len(other))if usable(trees[1-side],i)]
        target=other[opposite[-1]] if rng.rand()<.25 else rng.uniform(g.oracle.limits[:,0],g.oracle.limits[:,1]);nearest=valid[int(np.argmin(np.linalg.norm(np.asarray(nodes)[valid]-target,axis=1)))]
        delta=target-nodes[nearest];new=nodes[nearest]+delta*min(1.,.30/max(1e-12,np.linalg.norm(delta)))
        if not proposed(nodes[nearest],new):continue
        parents.append(nearest);nodes.append(new);ni=len(nodes)-1
        oi=opposite[int(np.argmin(np.linalg.norm(np.asarray(other)[opposite]-new,axis=1)))]
        if np.linalg.norm(other[oi]-new)>.65 or not proposed(new,other[oi]):continue
        p=trace(trees[side],ni);q=trace(trees[1-side],oi)
        waypoints=p+q[::-1]
        if side:waypoints=waypoints[::-1]
        full=[];certified=True
        for a,b in zip(waypoints[:-1],waypoints[1:]):
            e=certificate(a,b)
            if e is None:
                certificates[key(b,a)]=None;certified=False;break
            full.extend(e[:-1])
        if not certified:continue
        full.append(waypoints[-1]);return np.asarray(full),'bidirectional_RRT_proposals_final_continuous_certificate'
    return None,'budget_exhausted'

def reference_path(g,case,q0,qgoal):
    folder=OUT/'GEN/reference_paths';folder.mkdir(exist_ok=True)
    with(folder/(case+'.lock')).open('a')as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        return reference_path_locked(g,case,q0,qgoal)

def reference_path_locked(g,case,q0,qgoal):
    folder=OUT/'GEN/reference_paths';folder.mkdir(exist_ok=True);p=folder/(case+'.npz');meta=folder/(case+'.json')
    if p.exists():
        record=json.loads(meta.read_text())
        if record['geometry_sha256']!=sha(g.binary)or record['path_sha256']!=sha(p):raise RuntimeError('Reference proof geometry changed')
        with np.load(p)as z:return z['q'].copy()
    empty=np.empty((0,6));clear=[g.clearance(q,empty) for q in(q0,qgoal)]
    if min(x[1]for x in clear)<=.001 or min(x[2]for x in clear)<=.001:raise RuntimeError('Task endpoint has no1mm actual-mesh self/ground clearance: '+case+' '+str(clear))
    path,method=plan(g,q0,qgoal,empty,np.random.RandomState((SEED+int(case))%(2**32)))
    if path is None:raise RuntimeError('Fixed task empty-scene reference search exhausted: '+case)
    np.savez_compressed(p,q=path);save(meta,dict(case=case,method=method,geometry_sha256=sha(g.binary),path_sha256=sha(p),continuous_pairwise_proof=True))
    print('GEN empty-scene reference',case,method,len(path),'poses',flush=True);return path

def validate_reference(g,path,boxes):
    for a,b in zip(path[:-1],path[1:]):
        if g.edge(a,b,boxes)is None:return False
    return True

def environment_collision(g,path,boxes):
    for q in path:
        d=float(g.clearance(q,boxes)[0])
        if d<=0.:return dict(q=q.tolist(),environment_clearance_m=d,scope='Actual FCL collision on the fixed empty-scene reference path')
    return None

def narrow_crossing(g,path,boxes,axis):
    # A useful narrow channel must separate start and goal and actually be
    # crossed inside the common two-box wall slab, not merely approached.
    ee=g.oracle.transforms(path)['EE_link'][:,:3,3];perp=1-axis
    mid=(boxes[0,:3]+boxes[1,:3])/2;plane=mid[perp]
    if (ee[0,perp]-plane)*(ee[-1,perp]-plane)>=0:return None
    # Boxes were appended negative side first, then positive side.
    lo=boxes[0,axis]+boxes[0,axis+3]/2;hi=boxes[1,axis]-boxes[1,axis+3]/2
    zlo=max(b[2]-b[5]/2 for b in boxes[:2]);zhi=min(b[2]+b[5]/2 for b in boxes[:2])
    for i in range(len(path)-1):
        if (ee[i,perp]-plane)*(ee[i+1,perp]-plane)>0:continue
        a,b=path[i].copy(),path[i+1].copy();fa=ee[i,perp]-plane
        for _ in range(40):
            q=(a+b)/2;p=g.oracle.transforms(q[None])['EE_link'][0,:3,3];f=p[perp]-plane
            if fa*f>0:a=q;fa=f
            else:b=q
        if lo+.02<p[axis]<hi-.02 and zlo+.01<p[2]<zhi-.01:
            return dict(crossing_point_m=p.tolist(),separation_axis=int(axis),crossing_axis=int(perp),plane_m=float(plane),inner_faces_m=[float(lo),float(hi)],gap_m=float(hi-lo),common_vertical_slab_m=[float(zlo),float(zhi)],joint_edge_index=i,actual_FK_bisection_steps=40,start_goal_opposite_sides=True)
    return None

def world(path,boxes):
    tree=ET.parse(F0_SOURCE/'src/arm_description/worlds/maixsense_empty.world');w=tree.find('world')
    for i,b in enumerate(boxes):
        m=ET.SubElement(w,'model',name='generated_box_%02d'%i);ET.SubElement(m,'static').text='true';ET.SubElement(m,'pose').text=' '.join(map(str,[*b[:3],0,0,0]));link=ET.SubElement(m,'link',name='body')
        for role in ('collision','visual'):
            item=ET.SubElement(link,role,name=role);shape=ET.SubElement(ET.SubElement(item,'geometry'),'box');ET.SubElement(shape,'size').text=' '.join(map(str,b[3:]))
    tree.write(path)

def rng_record(rng):
    name,keys,position,gaussian,cached=rng.get_state()
    return [name,keys.tolist(),int(position),int(gaussian),float(cached)]

def restore_rng(rng,value):
    rng.set_state((value[0],np.asarray(value[1],np.uint32),int(value[2]),int(value[3]),float(value[4])))

def run(only_index=None):
    rows=design();g=Geometry();tasks=ROOT/'experiments/phase_e_static_baseline_20261030/template/fixed/runtime_inputs/phase_e_goal_sampling/phase_e_obstacle_goal_pool_30.json';cases=json.loads(tasks.read_text())['cases'];results=[]
    if only_index is not None:rows=[r for r in rows if r['index']==only_index]
    for row in rows:
        dest=OUT/'GEN'/('%02d'%row['index']);dest.mkdir(exist_ok=True);receipt=dest/'result.json'
        if receipt.exists():results.append(json.loads(receipt.read_text()));continue
        case=cases[int(row['case'])];q0=np.asarray(case['initial_q']);qgoal=np.asarray(case['terminal_best_q']);rng=np.random.RandomState(row['seed']);found=False
        from scipy.spatial.transform import Rotation
        target=g.oracle.transforms(qgoal[None])['EE_link'][0]
        goal_position_error=float(np.linalg.norm(target[:3,3]-case['goal_position']));goal_rotation_error=float(Rotation.from_matrix(Rotation.from_quat(case['goal_orientation']).as_matrix().T@target[:3,:3]).magnitude())
        if goal_position_error>.005 or goal_rotation_error>.05:raise RuntimeError('Retained terminal IK does not realize original task pose')
        reference=reference_path(g,row['case'],q0,qgoal)
        center=.5*(g.oracle.transforms(q0[None])['EE_link'][0,:3,3]+g.oracle.transforms(qgoal[None])['EE_link'][0,:3,3])
        checkpoint=dest/'generation_progress.json';identity=dict(script_sha256=sha(__file__),geometry_sha256=sha(g.binary),tasks_sha256=sha(tasks),design_sha256=sha(OUT/'GEN/design.json'))
        version=OUT/'GEN/source_versions'/(identity['script_sha256']+'.py');version.parent.mkdir(exist_ok=True)
        if not version.exists():
            temporary=version.with_name(version.name+'.new.'+str(os.getpid()));temporary.write_bytes(Path(__file__).read_bytes());os.replace(temporary,version)
        if sha(version)!=identity['script_sha256']:raise RuntimeError('Generator source archive differs')
        first=0
        if checkpoint.exists():
            old=json.loads(checkpoint.read_text())
            if old['identity']!=identity or old['index']!=row['index']or old['seed']!=row['seed']:raise RuntimeError('Cannot resume a generation RNG under different code/design')
            first=old['attempt'];restore_rng(rng,old['before_attempt_rng'])
            print('GEN resume',row['index'],'attempt',first+1,'same seed/state/budgets',flush=True)
        for attempt in range(first,300):
            progress=dict(identity=identity,index=row['index'],seed=row['seed'],attempt=attempt,before_attempt_rng=rng_record(rng),stage='constructing',wall_ns=time.time_ns())
            save(checkpoint,progress)
            g.environment_cache.clear()
            category=row['category'];n=int(rng.randint(1,5));boxes=[]
            if category=='no_workspace_obstacle':
                for _ in range(n):
                    angle=rng.uniform(-np.pi,np.pi);r=g.reach+.5+rng.rand()*.3;boxes.append([r*np.cos(angle),r*np.sin(angle),rng.uniform(.15,1.2),*rng.uniform(.08,.30,3)])
            elif category=='narrow_channel':
                n=max(2,n);axis=int(rng.randint(0,2));gap=rng.uniform(.22,.36);c=center+rng.uniform(-.12,.12,3);c[2]=np.clip(c[2],.2,1.)
                for sign in (-1,1):
                    size=rng.uniform(.12,.30,3);size[axis]=rng.uniform(.08,.16);pos=c.copy();pos[axis]+=sign*(gap+size[axis])/2;boxes.append([*pos,*size])
                while len(boxes)<n:boxes.append([*rng.uniform([-.7,-.7,.2],[.7,.7,1.0]),*rng.uniform(.08,.20,3)])
            else:
                for _ in range(n):
                    c=rng.uniform([-.75,-.75,.15],[.75,.75,1.1]) if category=='nonblocking' else center+rng.uniform([-.25,-.25,-.2],[.25,.25,.2]);c[2]=np.clip(c[2],.15,1.1);boxes.append([*c,*rng.uniform(.08,.32,3)])
            boxes=np.asarray(boxes);endpoints=[g.clearance(q,boxes) for q in (q0,qgoal)]
            if min(x[0] for x in endpoints)<.05 or min(x[1] for x in endpoints)<=.001 or min(x[2] for x in endpoints)<=.001:continue
            reference_clear=validate_reference(g,reference,boxes)
            detour_witness=None
            if category=='detour':
                if reference_clear:continue
                detour_witness=environment_collision(g,reference,boxes)
                if detour_witness is None:continue
            if category in ('nonblocking','no_workspace_obstacle') and not reference_clear:continue
            progress.update(stage='full_knowledge_path',boxes=boxes.tolist(),reference_clear=reference_clear,planning_begin_wall_ns=time.time_ns());save(checkpoint,progress)
            print('GEN attempt',row['index'],attempt+1,'reference_clear',reference_clear,'boxes',len(boxes),flush=True)
            path,method=(reference,'fixed_empty_scene_reference') if reference_clear else plan(g,q0,qgoal,boxes,rng)
            if path is None:continue
            crossing=None
            if category=='narrow_channel':
                crossing=narrow_crossing(g,path,boxes,axis)
                if crossing is None:continue
            np.savez_compressed(dest/'feasible_path.npz',q=path,boxes=boxes,q0=q0,qgoal=qgoal)
            world(dest/'scene.world',boxes)
            result=dict(**row,attempt=attempt+1,obstacles=[dict(center_m=b[:3].tolist(),size_m=b[3:].tolist()) for b in boxes],obstacle_count=len(boxes),feasible=True,planner=method,whole_arm_endpoint_clearance_lower_bound_m=[float(x[0]) for x in endpoints],empty_scene_reference_feasible=reference_clear,path_points=len(path),scene_sha256=sha(dest/'scene.world'),geometry_sha256=sha(g.binary),actual_collision_URDF_sha256=sha(g.urdf),path_sha256=sha(dest/'feasible_path.npz'),loaded=False,goal_position_error_m=goal_position_error,goal_rotation_error_rad=goal_rotation_error,
                direct_environment_collision=detour_witness,channel_crossing=crossing,empty_category='1–4 boxes outside proven whole-arm reach; zero workspace obstacles, preserving requested box-count range' if category=='no_workspace_obstacle' else None)
            result['generator_script_sha256']=identity['script_sha256']
            save(receipt,result);progress.update(stage='complete',result_sha256=sha(receipt),completed_wall_ns=time.time_ns());save(checkpoint,progress)
            results.append(result);found=True;print('GEN',row['index'],category,row['split'],'feasible',method,flush=True);break
        if not found:raise RuntimeError('Fixed scene seed exhausted feasibility generation '+str(row))
    if only_index is not None:return
    original=json.loads((OUT/'GEN/source_assignment.json').read_text())
    versions={str(r['index']):r.get('generator_script_sha256',original['source_sha256']if r['index']in original['completed_scene_indices']else None)for r in results}
    if any(v is None for v in versions.values()):raise RuntimeError('Missing per-scene generator source identity')
    save(OUT/'GEN/manifest.json',dict(design_sha256=sha(OUT/'GEN/design.json'),tasks_sha256=sha(tasks),scenes=results,development=10,test=30,loading_complete=False,all_meshes_actual_collision=True,maximum_joint_material_reach_bound_m=g.reach,generator_source_by_scene=versions,proposal_search_version_sha256=sha(__file__),
        parameters=dict(box_count=[1,4],box_size_m=[.08,.32],normal_centers_xyz_m=[[-.75,.75],[-.75,.75],[.15,1.1]],narrow_gap_m=[.22,.36],outside_reach_addition_m=[.5,.8],endpoint_clearance_m=.05,edge_max_L1_step_rad=.025,RRT_proposal_L1_step_rad=.05,proposal_is_not_a_path_certificate=True,edge_continuous_padding='Per-constraint material levers. Common ancestor rigid motions cancel for self pairs; endpoint lower bounds minus half-interval motion certify all intermediate poses. Actual STL FCL near constraints; outward AABB lower bounds for distant pairs. Detour requires positive FCL collision on the fixed empty-scene reference.',seed_attempt_budget=300,RRT_budget=2500),test_used_for_online_tuning=False))

def parallel(workers):
    from concurrent.futures import ThreadPoolExecutor
    rows=design();pending=[r['index']for r in rows if not(OUT/'GEN'/('%02d'%r['index'])/'result.json').exists()]
    identity=sha(__file__);enrollment=OUT/'GEN/parallel_current.json';save(enrollment,dict(parent_pid=os.getpid(),source_sha256=identity,active=True,workers=workers,pending=pending,one_exclusive_host_lease=True))
    def child(index):
        log=OUT/'GEN/worker_logs'/('%02d_%d.log'%(index,time.time_ns()));log.parent.mkdir(exist_ok=True);receipt=OUT/'GEN/parallel_workers'/('%02d.json'%index)
        with log.open('wb')as stream:
            env=dict(os.environ,CARE_GEN_PARENT_PID=str(os.getpid()),CARE_GEN_SOURCE_SHA256=identity)
            p=subprocess.Popen([sys.executable,'-u',str(Path(__file__).resolve()),'--worker-index',str(index)],env=env,stdout=stream,stderr=subprocess.STDOUT)
            row=dict(index=index,pid=p.pid,parent_pid=os.getpid(),source_sha256=identity,log=str(log),active=True,started_wall_ns=time.time_ns());save(receipt,row)
            code=p.wait();row.update(active=False,returncode=code,ended_wall_ns=time.time_ns());save(receipt,row);print('GEN worker',index,'exit',code,flush=True);return index,code
    try:
        with ThreadPoolExecutor(max_workers=workers)as pool:finished=list(pool.map(child,pending))
        failed=[i for i,c in finished if c]
        if failed:raise RuntimeError('Fixed scene workers failed; preserve their evidence: '+str(failed))
        run() # Read every completed receipt, then publish one ordered manifest.
    finally:
        save(enrollment,dict(parent_pid=os.getpid(),source_sha256=identity,active=False,workers=workers,pending=pending,one_exclusive_host_lease=True))

if __name__=='__main__':
    sys.path.extend([str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--workers',type=int,default=1);parser.add_argument('--worker-index',type=int);args=parser.parse_args()
    if args.worker_index is not None:
        parent=int(os.environ['CARE_GEN_PARENT_PID']);enrollment=json.loads((OUT/'GEN/parallel_current.json').read_text())
        if os.getppid()!=parent or not enrollment['active']or enrollment['parent_pid']!=parent or enrollment['source_sha256']!=sha(__file__)or os.environ['CARE_GEN_SOURCE_SHA256']!=sha(__file__)or args.worker_index not in enrollment['pending']:raise RuntimeError('Worker requires its active exclusive host parent')
        run(args.worker_index)
    else:
        if not 1<=args.workers<=4:raise RuntimeError('Offline scene workers must be1..4')
        with allocation('offline scene generation full knowledge'):
            if args.workers==1:run()
            else:parallel(args.workers)
