"""Reproducible measurement-only VisCDF exam on retained D1 and seeded D2."""
import argparse
from collections import Counter
import csv
import json
import os
import platform
from pathlib import Path
import sys
import time
import numpy as np
import torch
from common import ROOT, WORKTREE, STUDY, OUT, FRAMES, sha, save
from a1_oracle import Oracle, LO, HI, RES, SHAPE, MAP_SHAPE, center

SCRIPTS=WORKTREE/'src/care_visibility_cdf/scripts'
sys.path.insert(0,str(SCRIPTS))
from r1_visibility_model import load_r1_checkpoint
from evaluate_direct_vs_projection_ascent import build_model_from_checkpoint

HEADS=['union']+['S'+str(s) for s in range(8)]


def models():
    path=ROOT/'src/care_visibility_cdf/checkpoints/hierarchical9_r1_scratch50k/final.pt'
    view,metadata=load_r1_checkpoint(path,'cpu')
    oldfile=ROOT/'src/care_visibility_cdf/checkpoints/exp1_yiming_k500_fov_signed/final.pt'
    old=None;oldsha=None
    if oldfile.exists():
        ck=torch.load(oldfile,map_location='cpu',weights_only=False)
        old=build_model_from_checkpoint(ck,torch.device('cpu'))[0].eval().requires_grad_(False)
        oldsha=sha(oldfile)
    return view.full_model,old,dict(R1_sha256=sha(path),old_sha256=oldsha,
        checkpoint_training_delta_m=metadata['args'].get('delta'),training_args=metadata['args'])


def D1():
    source=STUDY/'612_round21/views/library.npz'
    meta=json.loads((STUDY/'612_round21/views/library.json').read_text())
    if sha(source)!=meta['sha256']:raise ValueError('D1 library hash differs')
    cells=json.loads((STUDY/'612_round21/observers/inputs.json').read_text())['cells']
    with np.load(source) as z:
        q=z['q'].copy();unconditional=z['unconditional'].copy();conditional=z['conditional'].copy()
        offsets=z['offsets'].copy();occupied=z['occupied'].copy()
    assert unconditional.shape[1]==int(np.ceil(np.prod(MAP_SHAPE)/64))
    points=LO+np.stack(np.unravel_index(cells,MAP_SHAPE),axis=1)*RES
    # Preserve historical map-rule union with every near guard FREE. This
    # is neither O2 point visibility nor an observed O4 label.
    hist=[]
    for i in range(len(q)):
        bits=unconditional[i].copy();a,b=offsets[i:i+2]
        if b>a:bits|=np.bitwise_or.reduce(conditional[a:b],axis=0)
        bits&=~occupied[i]
        hist.extend(bool(int(bits[c//64])&(1<<(c%64))) for c in cells)
    return dict(q=np.repeat(q,len(cells),axis=0),p=np.tile(points,(len(q),1)),
                source_sensor=np.full(len(q)*len(cells),-1,np.int8),historical_rule_free_all_guards=np.array(hist)),dict(
                source=str(source),source_sha256=sha(source),poses=len(q),cells=cells,pairs=len(q)*len(cells),
                actual_map_shape=MAP_SHAPE.tolist(),cell_centers=points.tolist())


def D2(oracle,uniform=200000,boundary=50000):
    rng=np.random.default_rng(2026120422)
    q=rng.uniform(oracle.limits[:,0],oracle.limits[:,1],size=(uniform,7))
    p=LO+np.column_stack([rng.integers(0,int(n),uniform) for n in SHAPE])*RES
    qs=[q];ps=[p];sensors=[np.arange(uniform,dtype=np.int32)%8]
    counts=[]
    for sensor in range(8):
        need=boundary//8+int(sensor<boundary%8);got=0;qq=[];pp=[]
        while got<need:
            n=max(1024,2*(need-got));cand=rng.uniform(oracle.limits[:,0],oracle.limits[:,1],size=(n,7))
            frames,_=oracle.frames(cand);head=frames[:,sensor]
            # Six balanced O1 planes, +/- 2.5 degrees or +/- 25mm around
            # boundaries; snapping is followed by an explicit boundary check.
            face=np.arange(n)%6;z=rng.uniform(.2,.7,n)
            ax=rng.uniform(-25,25,n);ay=rng.uniform(-33,33,n)
            for side,sgn in [(0,-1),(1,1)]:
                mask=face==side;ax[mask]=sgn*(25+rng.uniform(-2.5,2.5,mask.sum()))
            for side,sgn in [(2,-1),(3,1)]:
                mask=face==side;ay[mask]=sgn*(33+rng.uniform(-2.5,2.5,mask.sum()))
            for side,edge in [(4,.2),(5,.7)]:
                mask=face==side;z[mask]=edge+rng.uniform(-.025,.025,mask.sum())
            local=np.column_stack((z*np.tan(np.deg2rad(ax)),z*np.tan(np.deg2rad(ay)),z))
            world=center(head[:,:3,3]+np.einsum('nij,nj->ni',head[:,:3,:3],local))
            back=np.einsum('nji,nj->ni',head[:,:3,:3],world-head[:,:3,3]);bz=back[:,2]
            xa=np.abs(np.rad2deg(np.arctan2(back[:,0],bz)));ya=np.abs(np.rad2deg(np.arctan2(back[:,1],bz)))
            nearang=((abs(xa-25)<5)&(ya<=38)&(bz>=.175)&(bz<=.725))|((abs(ya-33)<5)&(xa<=30)&(bz>=.175)&(bz<=.725))
            neardep=(np.minimum(abs(bz-.2),abs(bz-.7))<=.025)&(xa<=30)&(ya<=38)
            valid=np.all((world>=LO-1e-10)&(world<=HI+1e-10),axis=1)&(nearang|neardep)
            ix=np.flatnonzero(valid)[:need-got];qq.append(cand[ix]);pp.append(world[ix]);got+=len(ix)
        qs.append(np.vstack(qq));ps.append(np.vstack(pp));sensors.append(np.full(need,sensor,np.int32));counts.append(got)
    return dict(q=np.vstack(qs),p=np.vstack(ps),source_sensor=np.concatenate(sensors),
                cohort=np.r_[np.zeros(uniform,np.uint8),np.ones(boundary,np.uint8)]),dict(
                seed=2026120422,uniform=uniform,boundary=boundary,boundary_per_sensor=counts,
                points='Uniform50mm lattice centers over declared VisCDF bounds; independent of the finite online map extent',
                boundary_definition='Near one of six O1 planes, post-snap angular distance <5deg or depth distance <=25mm',
                q='Independent uniform within full joint limits; boundary cohort conditioned on in-range boundary point',
                all_heads_evaluated_on_every_pair=True)


def evaluate(name,data,oracle,model,old):
    target=OUT/'A1'/name;target.mkdir(parents=True,exist_ok=True)
    predictions=[];oldpred=[];labels={};start=time.monotonic()
    for lo in range(0,len(data['q']),1024):
        q,p=data['q'][lo:lo+1024],data['p'][lo:lo+1024]
        x=torch.as_tensor(np.column_stack((p,q)),dtype=torch.float32)
        with torch.inference_mode():
            predictions.append(model(x).numpy())
            if old is not None:oldpred.append(old(x).numpy().reshape(-1))
        lab=oracle.labels(q,p)
        for k,v in lab.items():labels.setdefault(k,[]).append(v)
        if lo%16384==0:print(name,lo,'/',len(data['q']),'elapsed',round(time.monotonic()-start,1),flush=True)
    result=dict(data,prediction=np.concatenate(predictions),**{k:np.concatenate(v) for k,v in labels.items()})
    if oldpred:result['old_prediction']=np.concatenate(oldpred)
    np.savez_compressed(target/'pairs.npz',**result)
    save(target/'evaluation.json',dict(pairs=len(data['q']),elapsed_s=time.monotonic()-start,raw_sha256=sha(target/'pairs.npz')))
    return result


def stats(pred,truth):
    n=len(truth);tp=int(np.count_nonzero(pred&truth));fp=int(np.count_nonzero(pred&~truth));fn=int(np.count_nonzero(~pred&truth))
    return dict(n=n,visible=int(truth.sum()),tp=tp,fp=fp,fn=fn,
                agreement=None if not n else float(np.mean(pred==truth)),
                precision=None if tp+fp==0 else tp/(tp+fp),recall=None if tp+fn==0 else tp/(tp+fn))


def with_union(v):return np.column_stack((v.any(axis=1),v))


def tables(name,r):
    rows=[];bins=[];errors=[];pred=r['prediction']>=0
    # union grouping uses the sensor with greatest learned head, fixed for
    # every oracle. Per-head groups use their own geometric quantities.
    chosen=np.argmax(r['prediction'][:,1:],axis=1)
    ix=np.arange(len(chosen))
    expanded={k:np.column_stack((r[k][ix,chosen],r[k])) for k in ('z','edge_deg','self_blocked','scene_blocked')}
    for h,head in enumerate(HEADS):
        groups={'all':np.ones(len(pred),bool)}
        z=expanded['z'][:,h];edge=expanded['edge_deg'][:,h]
        for a,b in [(.02,.2),(.2,.7),(.7,.75)]:groups[f'depth_{a}_{b}']=(z>=a)&(z<b if b!=.75 else z<=b)
        groups['edge_<5deg']=(edge>=0)&(edge<5)
        groups['edge_5_15deg']=(edge>=5)&(edge<=15)
        groups['edge_>15deg']=edge>15;groups['outside_frustum_angle']=edge<0
        for k in ('self_blocked','scene_blocked'):
            groups[k]=expanded[k][:,h].astype(bool);groups['not_'+k]=~groups[k]
        if 'cohort' in r:
            groups['uniform']=r['cohort']==0;groups['boundary']=r['cohort']==1
        for oname in ('O1','O2','O3'):
            truth=with_union(r[oname])[:,h]
            for g,mask in groups.items():rows.append(dict(dataset=name,model='R1',head=head,oracle=oname,group=g,**stats(pred[mask,h],truth[mask])))
            if h==0 and 'old_prediction' in r:
                for g,mask in groups.items():rows.append(dict(dataset=name,model='old_scalar',head=head,oracle=oname,group=g,**stats(r['old_prediction'][mask]>=0,truth[mask])))
            edges=np.array([-np.inf,-1,-.5,-.2,-.1,-.05,0,.05,.1,.2,.5,1,np.inf])
            values=r['prediction'][:,h]
            for a,b in zip(edges[:-1],edges[1:]):
                mask=(values>=a)&(values<b);n=int(mask.sum())
                bins.append(dict(dataset=name,model='R1',head=head,oracle=oname,lower=str(a),upper=str(b),n=n,
                                 visible_fraction=None if not n else float(truth[mask].mean())))
                if h==0 and 'old_prediction' in r:
                    oldmask=(r['old_prediction']>=a)&(r['old_prediction']<b);oldn=int(oldmask.sum())
                    bins.append(dict(dataset=name,model='old_scalar',head=head,oracle=oname,lower=str(a),upper=str(b),n=oldn,
                                     visible_fraction=None if not oldn else float(truth[oldmask].mean())))
        o1=with_union(r['O1'])[:,h];o3=with_union(r['O3'])[:,h]
        for kind,mask in [('false_visible',pred[:,h]&~o3),('missed_visible',~pred[:,h]&o3)]:
            causes=np.full(len(pred),'other_fov_semantics',object)
            # O1 disagreement is the learning error requested in the plan.
            # For agreement with O1, changed physical semantics explain O3.
            causes[pred[:,h]!=o1]='learning'
            changed=(pred[:,h]==o1)
            if h:
                near=(r['z'][:,h-1]<.2);far=(r['z'][:,h-1]>.7)
                selfblock=r['frustum'][:,h-1]&r['self_blocked'][:,h-1]
                scene=r['O2'][:,h-1]&r['scene_blocked'][:,h-1]
            else:
                # Attribution follows the O1-visible heads for FP and the
                # O3-visible heads for FN; do not select a convenient head.
                near=(r['O3']&(r['z']<.2)).any(axis=1)
                far=(r['O3']&(r['z']>.7)).any(axis=1)
                selfblock=(r['O1']&r['self_blocked']).any(axis=1)
                scene=(r['O1']&r['O2']&r['scene_blocked']).any(axis=1)
            for label,condition in [('far',far),('near',near),('scene_occlusion',scene),('self_occlusion',selfblock)]:
                causes[changed&condition]=label
            counts=Counter(causes[mask]);total=int(mask.sum())
            for rank,(cause,count) in enumerate(counts.most_common(),1):
                errors.append(dict(dataset=name,head=head,kind=kind,rank=rank,cause=cause,n=count,total=total,fraction=count/total))
    dest=OUT/'A1'/name
    for fname,records in [('metrics.csv',rows),('value_bins.csv',bins),('error_sources.csv',errors)]:
        with (dest/fname).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    save(dest/'summary.json',dict(overall=[x for x in rows if x['group']=='all'],errors=errors,
        attribution='Exclusive: learning if prediction differs from O1; otherwise changed range/occlusion semantics; remaining angular FOV change is explicit other, never relabeled to pass acceptance.',
        union_grouping='For geometric groups use argmax learned sensor head (union prediction stays dedicated union output)',
        other_at_most_10_percent=all(x['fraction']<=.1 for x in errors if x['cause'].startswith('other'))))


def timing(model,old,data,repeats=1000,only_sensors=False):
    result={}
    methods=[('R1_S'+str(s),lambda x,s=s:model.forward_sensor(x,s)) for s in range(8)]
    if not only_sensors:methods=[('R1_all9',model),('R1_union',model.forward_union),('old_scalar',old)]+methods
    for name,m in methods:
        if m is None:continue
        result[name]={}
        for batch in (1,64,256,1024):
            x=torch.as_tensor(np.column_stack((data['p'][:batch],data['q'][:batch])),dtype=torch.float32)
            with torch.inference_mode():
                for _ in range(30):m(x)
                times=[]
                for _ in range(repeats):
                    begin=time.perf_counter_ns();m(x);times.append((time.perf_counter_ns()-begin)/1e6)
            result[name][str(batch)]=dict(repeats=repeats,p50_ms=float(np.percentile(times,50)),p99_ms=float(np.percentile(times,99)),max_ms=max(times))
            print('latency',name,batch,result[name][str(batch)],flush=True)
    file=OUT/'A1/latency.json'
    if only_sensors and file.exists():
        previous=json.loads(file.read_text())['measurements'];previous.update(result);result=previous
    save(file,dict(threads=torch.get_num_threads(),interop_threads=torch.get_num_interop_threads(),
        mkl_available=torch.backends.mkl.is_available(),torch=torch.__version__,cpu=platform.processor(),
        cpuinfo=Path('/proc/cpuinfo').read_text().split('model name')[1].split('\n')[0].strip(),
        measurements=result,scope='Wall time, CPU FP32, eager MKL; no ROS serialization or graph compilation'))


def main():
    p=argparse.ArgumentParser();p.add_argument('--uniform',type=int,default=200000);p.add_argument('--boundary',type=int,default=50000)
    p.add_argument('--skip-timing',action='store_true');p.add_argument('--timing-repeats',type=int,default=1000)
    a=p.parse_args();torch.set_num_threads(2);torch.set_num_interop_threads(2)
    os.environ['CARE_VISIBILITY_BACKEND']='r1';model,old,receipt=models();oracle=Oracle()
    save(OUT/'A1/model.json',receipt);save(OUT/'A1/oracle.json',oracle.receipt())
    for name,build in [('D1',lambda:D1()),('D2',lambda:D2(oracle,a.uniform,a.boundary))]:
        file=OUT/'A1'/name/'pairs.npz'
        if file.exists():
            with np.load(file) as z:r={k:z[k].copy() for k in z.files}
        else:
            data,meta=build();save(OUT/'A1'/name/'dataset.json',meta);r=evaluate(name,data,oracle,model,old)
        tables(name,r)
        if name=='D2' and not a.skip_timing:timing(model,old,r,a.timing_repeats)


if __name__=='__main__':
    from pathlib import Path
    main()
