"""Compare native sensor-free writes with first measured use of each bootstrap cell."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
from compute_fixed_mount_mask import RobotGeometry, distance
from audit_mount_envelope import replay
from round14_prior_inputs import TAGS
from run_round8_regression import STUDY, load, save
from unified_margin import LINKS


def dependencies(first_use_ns,first_free_ns):
    use=np.asarray(first_use_ns);free=np.asarray(first_free_ns)
    return (use>0)&((free==0)|(use<free))


def analyze(root):
    out=root/STUDY/'612_round14/p1'
    deployment=load(root/STUDY/'612_round10/j1/i3a/deployment.json')
    table=load(Path(deployment['approved_unified_file']))
    margins=np.asarray([table['links'][link]['r_m'][0] for link in LINKS])
    union=np.zeros(replay.N,bool); summaries=[]
    for tag in TAGS:
        folder=out/tag; inputs=load(folder/'inputs.json')
        priors=np.load(folder/'native_priors.npz'); sensor=np.load(folder/'sensor_first_write.npz')
        physical=np.load(root/STUDY/'612_round13/floor'/tag/(tag+'_physical.npz'))
        model=RobotGeometry(Path(inputs['source_runtime'])/'src/arm_description/urdf/Arm_with_self_filter_collision.urdf')
        ids=np.flatnonzero(priors['large']); xyz=replay.COORDS[ids]
        n=len(ids); used=np.zeros((2,n),np.int64); owner=np.full((2,n),-1,np.int16)
        touched=np.zeros((2,n),np.uint16)
        for lo in range(0,len(physical['q']),128):
            q=physical['q'][lo:lo+128]; stamps=physical['t_ns'][lo:lo+128]
            poses=model.poses(LINKS,q)
            for j,link in enumerate(LINKS):
                ds=np.full((len(q),n),np.inf)
                for p in model.geometry_by_link[link]:
                    T=poses[link]@p['origin']
                    local=np.einsum('nvi,nij->nvj',xyz[None]-T[:,None,:3,3],T[:,:3,:3])
                    ds=np.minimum(ds,distance(p,local))
                for b,threshold in enumerate((margins[j],.005)):
                    inside=ds<threshold
                    hit=inside.any(axis=0)
                    first=stamps[np.argmax(inside,axis=0)]
                    update=hit&((used[b]==0)|(first<used[b]))
                    used[b,update]=first[update];owner[b,update]=j
                    touched[b,hit]|=1<<j
            if lo%1024==0:print(tag,lo,len(physical['q']),flush=True)
        main=sensor['main_ns'][ids];strict=sensor['strict_ns'][ids]
        dep=dependencies(used[0],main)
        extra=priors['extra'][ids];union[ids[dep&extra]]=True
        groups={}
        for label,mask in (('extra936',extra),('control291',~extra)):
            subset=mask&dep
            groups[label]=dict(cells=int(mask.sum()),used=int((mask&(used[0]>0)).sum()),
                dependency_main=int(subset.sum()),dependency_strict=int((mask&(used[0]>0)&((strict==0)|(used[0]<strict))).sum()),
                dependency_main_never_written_end=int((subset&(main==0)).sum()),
                dependency_strict_never_written_end=int((mask&(used[0]>0)&((strict==0)|(used[0]<strict))&(strict==0)).sum()),
                first_h_before_main=int((mask&(used[1]>0)&((main==0)|(used[1]<main))).sum()),
                by_first_link={link:int((subset&(owner[0]==j)).sum()) for j,link in enumerate(LINKS)},
                by_height={f'{z:.2f}-{z+.25:.2f}m':int((subset&(xyz[:,2]>=z)&(xyz[:,2]<z+.25)).sum()) for z in np.arange(0,1.25,.25)},
                by_azimuth={str(j):int((subset&((np.floor((np.arctan2(xyz[:,1],xyz[:,0])+np.pi)/(np.pi/4)).astype(int)%8)==j)).sum()) for j in range(8)})
        np.savez_compressed(folder/'dependencies.npz',ids=ids,first_use_ns=used,first_link=owner,
            link_bits=touched,dependency=dep,extra=extra,main_ns=main,strict_ns=strict)
        with (folder/'cells.csv').open('w') as f:
            writer=csv.writer(f);writer.writerow(['cell','group','x_m','y_m','z_m','sensor_main_ns','sensor_strict_ns','first_r0_use_ns','first_h_use_ns','first_link','dependent_main','never_written_end'])
            for i,k in enumerate(ids):writer.writerow([int(k),'extra936' if extra[i] else 'control291',*xyz[i],int(main[i]),int(strict[i]),int(used[0,i]),int(used[1,i]),LINKS[owner[0,i]] if owner[0,i]>=0 else '',bool(dep[i]),bool(main[i]==0)])
        summary=dict(tag=tag,groups=groups,frames=len(physical['q']),r0_m=dict(zip(LINKS,margins)),
            source_clock='recorded validated ray source stamp; acknowledged native replay writes',
            caveat='All recorded window packets replayed. Exact historical subscriber consumption cannot be reconstructed from bag delivery alone.',
            recorded_packets=inputs['recorded_valid_packets'],summary_packet_counter=inputs['native_final_packet_count'])
        save(folder/'dependency_summary.json',summary);summaries.append(summary);print(summary,flush=True)
    np.savez_compressed(out/'dependency_union.npz',mask=union)
    save(out/'dependency_summary.json',dict(windows=summaries,union_extra_cells=int(union.sum()),
        pdep_cells=int(union.sum()+291),approved_table=deployment['approved_unified_file']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);a=p.parse_args();analyze(a.workspace)
