"""Read-only current-envelope audit on both R0 holdouts; never fits a table."""
import argparse,hashlib
from collections import Counter,defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from round18_protocol import stage,enabled,W
from run_round8_regression import STUDY,load,save,digest
from round9_physical_sources import Trial,LINKS
from brake_start_trials import MODEL
from brake_start_envelope import geometry
from calibrate_tracking_envelope import displacements
from audit_g2_material import material_witness
from j1_brake_holdout import stop_evidence

EXPECTED='fb9fc5df85b6f791aef9ea5e938b389e5de6d687d1c18354612b61f8dddb2c8b'
METHOD='r18_full_pre_post_same_material_v2'

def interval_status(lower,upper,limit):
    if lower>upper+1e-9:raise ValueError('Inverted material excursion bounds')
    if lower>limit+1e-10:return 'confirmed_overrun'
    if upper<=limit+1e-10:return 'pass'
    return 'unresolved_enclosure'

def current_table(root):
    path=root/'.runtime_tmp/c627gf014e1/baseline/fixed/runtime/brake_start_envelope.json'
    if digest(path)!=EXPECTED:raise ValueError('Current approved table changed')
    return path,load(path)

def one(job):
    root,cohort,path,label,model=job;dest=stage(root)/'s0/trials'/(label+'_'+path.name)
    fingerprint=digest(path)
    if dest.exists():
        d=load(dest)
        if d['input_sha256']==fingerprint and d['table_sha256']==EXPECTED and d.get('method')==METHOD:return d
    row=dict(cohort=label,index=int(path.stem),input_sha256=fingerprint,table_sha256=EXPECTED,method=METHOD,
       invalid=False,physical=[],conservative=[],tracking=[],mainline_physical_problem=False)
    try:
        x=Trial(cohort,path);tail,stop=stop_evidence(x)
        if not stop['physical_rest_confirmed']:raise ValueError('No sustained physical rest')
        g,solids=geometry(W/MODEL);idx=np.flatnonzero(x.ns>=x.native['trigger_ns']-50_000_000)
        ns=x.ns[idx];phy=x.phy[idx]
        qq=np.stack((phy['q'],phy['post_q']),axis=1).reshape(-1,7)
        if len(tail):qq=np.vstack((qq,np.stack((tail['q'],tail['post_q']),axis=1).reshape(-1,7)))
        poses=g.poses(LINKS,qq);past=np.flatnonzero(ns<=x.native['trigger_ns']);trigger=int(past[-1])
        if ns[trigger]!=x.native['trigger_ns']:raise ValueError('Missing trigger pose')
        header_stamps=set(x.controls['joint'][:,0].astype(np.int64).tolist())
        measurement=cohort.parent/(cohort.name+'_measurement')/'measured'/path.name
        m=load(measurement) if measurement.exists() else None
        if m is not None and m['input_trial_sha256']!=fingerprint:raise ValueError('Tracking source identity differs')
        edges=np.asarray(model['speed_upper_mps'])
        for link in LINKS:
            tab=model['links'][link];p=poses[link];act=p[::2];post=p[1::2]
            lever=np.asarray(tab['lever_m']);cap=tab['max_calibrated_speed_mps']
            speeds={'measured':abs(x.phy['v'][idx[past]])@lever,'signed':abs(x.sv[idx[past]])@lever}
            # Physical(a): actual source pose to every later measured material
            # pose, including source age, response and post-stop settling.
            step=displacements(act,post,solids[link])[1]
            if len(step)>1:step[:-1]+=displacements(post[:-1],act[1:],solids[link])[1]
            trigger_stop=displacements(np.broadcast_to(act[trigger],p[2*trigger:].shape),p[2*trigger:],solids[link])[1].max()
            pre_length=np.r_[np.cumsum(step[:trigger][::-1])[::-1],0.]
            src_to_trigger=displacements(act[past],np.broadcast_to(act[trigger],act[past].shape),solids[link])[1]
            bins=np.searchsorted(edges,speeds['measured'],side='left');groups=defaultdict(list)
            for j,b in enumerate(bins):groups[int(b)].append(j)
            for b,js in groups.items():
                limit=tab['s_m'][b] if b<len(edges) else None;witnesses=[]
                for j in js:
                    v=float(speeds['measured'][j]);inside=v<=cap and limit is not None
                    a=int(past[j]);upper=float(pre_length[a]+trigger_stop)
                    terminal=displacements(act[a:a+1],post[-1:],solids[link])[0][0];lower=float(terminal);at=len(p)-1
                    # Exact whole-solid witnesses are necessary only where the
                    # cheap proven path bound cannot already certify the bin.
                    if inside and upper>limit+1e-10:
                        lower,upper,k=material_witness(act[a],p[2*a:],solids[link]);at=2*a+k
                    witnesses.append(dict(source_ns=int(ns[a]),source_is_received_header=int(ns[a]) in header_stamps,
                        speed_mps=v,age_ms=float((x.native['trigger_ns']-ns[a])/1e6),lower_m=lower,upper_m=upper,
                        target_pose_index=int(at),status=interval_status(lower,upper,limit) if inside else 'outside_domain'))
                counts=dict(Counter(w['status'] for w in witnesses));supported=[w for w in witnesses if w['status']!='outside_domain']
                result=dict(link=link,bin=b,sources=len(js),allowed_s_m=limit,counts=counts,
                   lower_m=max((w['lower_m'] for w in supported),default=None),upper_m=max((w['upper_m'] for w in supported),default=None),
                   witnesses=witnesses)
                row['physical'].append(result)
                if counts.get('confirmed_overrun'):row['mainline_physical_problem']=True
            # Conservative(b): exactly the R0 full50ms triangle enclosure,
            # both measured and signed source-speed bins, kept distinct from(a).
            for role,vv in speeds.items():
                for b in np.unique(np.searchsorted(edges,vv,side='left')):
                    b=int(b);js=np.flatnonzero(np.searchsorted(edges,vv,side='left')==b)
                    js=js[vv[js]<=cap]
                    if not len(js):continue
                    bvals=src_to_trigger[js]+trigger_stop;k=int(js[np.argmax(bvals)])
                    limit=tab['s_m'][b];high=float(src_to_trigger[k]+trigger_stop)
                    row['conservative'].append(dict(link=link,bin=b,role=role,sources=len(js),upper_m=high,
                       allowed_s_m=limit,passed=limit is not None and high<=limit+1e-10,
                       source_ns=int(ns[past[k]]),speed_mps=float(vv[k]),age_ms=float((x.native['trigger_ns']-ns[past[k]])/1e6),
                       source_age_shift_upper_m=float(src_to_trigger[k]),trigger_to_rest_upper_m=float(trigger_stop)))
            if m is not None:
                for b,c in enumerate(m['links'][link]['e']):
                    if c['value'] is None:continue
                    limit=tab['e_m'][b];lo=0.;hi=float(c['value'])
                    if limit is not None and hi>limit+1e-10:
                        at=int(c['witness_ros_ns']);ref=x.controls['ref'];j=int(np.searchsorted(ref[:,0],at))
                        k=int(np.searchsorted(x.ns,at))
                        if j>=len(ref) or int(ref[j,0])!=at or k>=len(x.ns) or x.ns[k]!=at:raise ValueError('Missing exact e witness')
                        pp=g.poses([link],np.vstack((ref[j,1:8],x.phy['q'][k])))[link]
                        lower,upper=displacements(pp[:1],pp[1:],solids[link]);lo=float(lower[0]);hi=float(upper[0])
                    status=interval_status(lo,hi,limit) if limit is not None else 'outside_domain'
                    row['tracking'].append(dict(link=link,bin=b,allowed_e_m=limit,lower_m=lo,upper_m=hi,status=status,
                        witness_ns=c.get('witness_ros_ns'),witness_speed_mps=c.get('witness_speed_mps')))
                    if status=='confirmed_overrun':row['mainline_physical_problem']=True
        row['physical_stop']=stop;row['trigger_ns']=x.native['trigger_ns'];row['first_brake_ns']=x.times['first_confirmed_actuator_braking_command_by_ns']
    except (ValueError,KeyError,IndexError) as error:
        row.update(invalid=True,error=type(error).__name__+': '+str(error))
    save(dest,row);return row

def run(root,workers=4):
    enabled('CARE_ROUND18_S0');path,model=current_table(root);base=root/STUDY/'612_round17/calibration/R0'
    jobs=[]
    for label,folder in [('R0_v1',base/'independent'),('R0_v2',base/'v2_all_source_phases/independent')]:
        files=sorted((folder/'trials').glob('*.json'))
        if len(files)!=210:raise ValueError('R0 holdout missing')
        jobs.extend((root,folder,f,label,model) for f in files)
    rows=[]
    with ProcessPoolExecutor(workers) as pool:
        for row in pool.map(one,jobs,chunksize=1):
            rows.append(row)
            if len(rows)%20==0:print('S0',len(rows),'/',len(jobs),'physical problem trials',sum(x['mainline_physical_problem'] for x in rows),flush=True)
    tables=defaultdict(Counter)
    for row in rows:
        if row['invalid']:continue
        for kind in ['physical','conservative','tracking']:
            seen=defaultdict(list)
            for cell in row[kind]:seen[cell['link'],cell['bin']].append(cell)
            for key,cells in seen.items():
                book=tables[(kind,*key)];book['trials']+=1
                if kind=='physical':
                    counts=Counter()
                    for c in cells:counts.update(c['counts'])
                    status='confirmed_overrun' if counts['confirmed_overrun'] else 'unresolved_enclosure' if counts['unresolved_enclosure'] else 'outside_domain' if counts['outside_domain'] else 'pass'
                elif kind=='conservative':status='pass' if all(c['passed'] for c in cells) else 'enclosure_failed'
                else:status='confirmed_overrun' if any(c['status']=='confirmed_overrun' for c in cells) else 'unresolved_enclosure' if any(c['status']=='unresolved_enclosure' for c in cells) else 'pass'
                book[status]+=1
    result=dict(trials=len(rows),invalid_trials=[dict(cohort=r['cohort'],index=r['index'],error=r['error']) for r in rows if r['invalid']],
       mainline_physical_problem_trials=[dict(cohort=r['cohort'],index=r['index']) for r in rows if r['mainline_physical_problem']],
       table=[dict(kind=k[0],link=k[1],bin=k[2],**v) for k,v in sorted(tables.items())],
       table_sha256=EXPECTED,current_table_unchanged=True,no_refit=True,
       physical_scope='Same actual material source-to-rest sweep from every1ms phase in prior50ms; received-header membership explicitly marked. Non-header phases are legal source-age counterexamples, not claims of an online packet incident.',
       conservative_scope='R0 trigger-to-rest whole-solid upper plus source-to-trigger upper; measured/signed source roles. An enclosure failure alone is not a physical overrun.',
       source_model=str(path))
    save(stage(root)/'s0/summary.json',result);print('S0 final',len(rows),'invalid',len(result['invalid_trials']),'physical problem',len(result['mainline_physical_problem_trials']),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);p.add_argument('--workers',type=int,default=4);a=p.parse_args();run(a.workspace,a.workers)
