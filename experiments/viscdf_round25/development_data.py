"""Reduce immutable2424 physical trials without future-command leakage.

The error is at corresponding physical time/material. Its trial maximum is a
sufficient statistic because the registered origin-speed bin remains fixed
through the entire stop, including rest. Every available state age is retained.
"""
import gc,gzip,sys
import numpy as np
from round25_common import *
sys.path.extend([str(WORKTREE/'experiments/viscdf_round24'),str(WORKTREE/'experiments/viscdf_round23'),
                str(ROOT/'.worktrees/online-planner-612/scripts'),str(ROOT/'.worktrees/online-planner-612/experiments/online_handoff_612')])
from tb1_measure import Session,PHYSICS
from tb1_materials import SPEED_UPPER,bins,interpolate
from tb1_motion import Motion
from command_proof import WIRE


class Archives:
    def __init__(self):
        self.registry=json.loads((R24/'disk/trial_stream_archives.json').read_text())['rows'];self.restored=[]
    def source(self,path):
        path=Path(path)
        if path.exists():return path
        key=str(path)
        if key not in self.registry:key=str(path.resolve())
        row=self.registry[key];compressed=Path(row['destination'])
        if sha(compressed)!=row['compressed_sha256']:raise RuntimeError('Compressed physical source changed')
        target=TMP/'physical_restore'/(row['source_sha256']+'.bin');target.parent.mkdir(exist_ok=True)
        if not target.exists():
            live=json.loads((DISK/'live.json').read_text())
            if live['project_upper_bytes']+row['source_bytes']>92_000_000_000:raise RuntimeError('Restore would exceed pause threshold')
            temporary=target.with_suffix('.new');h=hashlib.sha256()
            with gzip.open(compressed,'rb')as a,temporary.open('wb')as b:
                for block in iter(lambda:a.read(4<<20),b''):h.update(block);b.write(block)
            if h.hexdigest()!=row['source_sha256']:raise RuntimeError('Restored physical source SHA differs')
            os.replace(temporary,target)
        if target.stat().st_size!=row['source_bytes']or sha(target)!=row['source_sha256']:raise RuntimeError('Restore identity differs')
        self.restored.append((target,row));return target
    def clear(self):
        rows=[]
        for path,row in self.restored:
            if path.exists():
                if sha(path)!=row['source_sha256']:raise RuntimeError('Refuse to delete a changed restored source')
                path.unlink();rows.append(dict(path=str(path),original_sha256=row['source_sha256'],compressed=str(row['destination'])))
        if rows:save(OUT/'disk'/('restored_duplicate_cleanup_'+str(time.time_ns())+'.json'),dict(rows=rows,unique_information_deleted=False))
        self.restored=[]


class ReadOnlySession(Session):
    def __init__(self,path,archives):
        self.path=Path(path);file=archives.source(self.path/'physics.bin')
        self.physics=np.memmap(file,dtype=PHYSICS,mode='r',shape=(file.stat().st_size//PHYSICS.itemsize,))
        if np.any(np.diff(self.physics['ns'])!=1_000_000):raise RuntimeError('Physics1ms gap')
        parts=[]
        files=set((self.path/'command_audit').glob('*.bin'))|{Path(str(f)[:-3])for f in(self.path/'command_audit').glob('*.bin.gz')}
        for original in sorted(files):
            file=archives.source(original);a=np.fromfile(file,WIRE)
            if len(a)and(a['seq'][0]!=1 or np.any(np.diff(a['seq'].astype(np.int64))!=1)):raise RuntimeError('Producer sequence gap')
            parts.append(a[a['stage']==3])
        self.commands=np.concatenate(parts);self.commands=self.commands[np.argsort(self.commands['end'],kind='stable')]
    def close(self):
        self.physics._mmap.close();del self.physics,self.commands


def velocity_upper(state,decision,history,extra=None):
    """Exact port of unchanged monitorVelocityEnvelope, independently checked below."""
    history=np.asarray(history,float);first=0;cutoff=decision-21_000_000
    while first+1<len(history)and history[first+1,0]<=cutoff:first+=1
    used=history[first:];used=used[used[:,0]<=decision+10_000_000]
    result=np.maximum(abs(np.asarray(state[8:15])),np.max(abs(used[:,1:]),axis=0))
    if extra is not None:result=np.maximum(result,abs(np.asarray(extra)))
    return result


def entries():
    result=[]
    for cohort in ('fit','validation1','validation2'):
        for f in sorted((R23/'TB1'/cohort/'trials').glob('*.json')):
            result.append(dict(id='TB1_'+cohort+'_'+f.stem,file=f,cohort='TB1_'+cohort,
                               material=R24/'TB2/development'/cohort/f.name,speed=R23/'TB1'/cohort/'features'/f.name))
    for f in sorted((R24/'TB2/V3/trials').glob('*.json')):
        result.append(dict(id='V3_'+f.stem,file=f,cohort='V3',material=R24/'TB2/V3/features'/f.name,speed=R24/'TB2/V3/features'/f.name))
    for f in sorted((R24/'TB2/pre_M_correction/P3/S2/boundary/trials').glob('*.json')):
        result.append(dict(id='boundary_'+f.stem,file=f,cohort='boundary',material=R24/'TB2/pre_M_correction/P3/S2/boundary/assessment'/f.name))
    for f in sorted((R24/'TB2/V4/trials').glob('*.json')):
        result.append(dict(id='V4_'+f.stem,file=f,cohort='V4',material=R24/'TB2/V4/features'/f.name,speed=R24/'TB2/V4/features'/f.name))
    if len(result)!=2424:raise RuntimeError('Require exact2424 development trials')
    return result


def run():
    rule=json.loads((OUT/'TB3/preregistration.json').read_text());baseline=json.loads((R24/'TB2/e_M.json').read_text())
    header=WORKTREE/'src/care_confidence_map/include/care_confidence_map/tb1_motion.hpp'
    if sha(header)!=baseline['implementation_sha256']:raise RuntimeError('Canonical predictor changed')
    lever=np.asarray([baseline['lever_m'][link]for link in LINKS]);motion=Motion();archives=Archives();session=None;session_key=None;records=[]
    enrolled=entries();correction=json.loads((R24/'TB2/M_correction_once.json').read_text());boundary_sources={r['index']:r for r in correction['new_observations']if r['cohort']=='production_boundary_now_development'}
    try:
        for number,item in enumerate(enrolled):
            target=OUT/'TB3/development'/(item['id']+'.json');row=json.loads(item['file'].read_text());material=json.loads(item['material'].read_text())
            identity=dict(trial_sha256=sha(item['file']),material_summary_sha256=sha(item['material']),predictor_sha256=sha(header),preregistration_sha256=sha(OUT/'TB3/preregistration.json'))
            if target.exists():
                record=json.loads(target.read_text())
                if record['identity']!=identity:raise RuntimeError('Development cache identity changed')
                records.append(record);continue
            if row['controller_fingerprint']!=CONTROLLER:raise RuntimeError('Wrong development controller')
            if item['cohort']=='V4'and row['position_limit_envelope']is not False:raise RuntimeError('Excluded setting entered development')
            maximum=np.zeros(7);all_ages=[]
            if item['cohort']=='boundary':
                packet=Path(row['trial'])/'cleanup_stop.npz'
                if sha(packet)!=row['cleanup_physical_sha256']:raise RuntimeError('Boundary physical packet changed')
                inp=row['cleanup_input'];state=np.asarray(inp['state']);decision=inp['decision_ns'];history=np.asarray(inp['history'],float)
                with np.load(packet)as z:
                    physical=z['physics'].copy();pred_times=z['predicted_ns'].copy();pred_q=z['predicted_q'].copy()
                times=np.column_stack((physical['ns']-1_000_000,physical['ns'])).reshape(-1)
                actual=np.stack((physical['state'][:,:7],physical['state'][:,14:21]),axis=1).reshape(-1,7)
                keep=times>=decision;times=times[keep];actual=actual[keep]
                if np.any(np.diff(physical['ns'])!=1_000_000)or int(physical['contacts'].sum()):raise RuntimeError('Boundary physics gap/contact')
                predicted=interpolate(pred_times,pred_q,times);maximum=abs(predicted-actual).max(axis=0)
                speed=velocity_upper(state,decision,history,inp.get('pending_velocity_upper'));material_speed=lever@speed
                previous=boundary_sources[row['index']]
                if not np.allclose(material_speed,previous['material_speed_upper_mps'],atol=1e-12,rtol=0):raise RuntimeError('Boundary velocity envelope differs from native source')
                error=np.asarray(material['observed_max_error_m']);all_ages=[decision-int(state[0])]
                origin_joint=speed;checks=len(times)
            else:
                key=row['session']
                if key!=session_key:
                    if session is not None:session.close();session=None;archives.clear();gc.collect()
                    session=ReadOnlySession(key,archives);session_key=key
                times,actual,_,contacts=session.observed(row['decision_ns'],row['end_ns'])
                if contacts:raise RuntimeError('Development physical contact')
                if sha(row['raw'])!=row['raw_sha256']:raise RuntimeError('Raw measured-state source changed')
                with np.load(row['raw'])as z:states=z['joint'].copy()
                first=np.asarray(row['state_at_decision']);states=states[(states[:,0]>=row['decision_ns']-50_000_000)&(states[:,0]<=row['decision_ns'])]
                states=np.vstack([first,states[states[:,0]!=first[0]]]);origin_joint=None
                for ordinal,state in enumerate(states):
                    ht,hv=session.known_history(row,**({}if ordinal==0 else dict(state_ns=int(state[0]))))
                    predicted=motion.predict(state[1:8],state[8:15],int(state[0]),row['decision_ns'],ht,hv,latency_ns=21_000_000)
                    if ordinal==0:origin_joint=abs(predicted['command'][0])
                    qp=interpolate(predicted['times_ns'],predicted['q'],times);maximum=np.maximum(maximum,abs(qp-actual).max(axis=0));all_ages.append(row['decision_ns']-int(state[0]))
                material_speed=lever@origin_joint;cached=json.loads(item['speed'].read_text())['predicted_origin_material_speed_mps']
                if not np.allclose(material_speed,cached,atol=1e-12,rtol=0):raise RuntimeError('Origin velocity differs from old physical assessment')
                maxima=material.get('maxima_m',material.get('observed_maxima_m'))['M']
                if any(len(v)!=1 for v in maxima):raise RuntimeError('Origin bin was not fixed through the stop')
                band=bins(material_speed)
                if any(str(int(b))not in maxima[j]for j,b in enumerate(band)):raise RuntimeError('Material source bin differs')
                error=np.asarray([list(v.values())[0]for v in maxima]);checks=len(times)*len(states)
            if max(all_ages)>50_000_000 or min(all_ages)<0:raise RuntimeError('State age outside registered domain')
            record=dict(id=item['id'],cohort=item['cohort'],index=row['index'],identity=identity,
                        material_source_speed_mps=material_speed.tolist(),material_max_error_m=error.tolist(),
                        joint_origin_abs_velocity_rad_s=np.asarray(origin_joint).tolist(),joint_max_error_rad=maximum.tolist(),
                        evaluated_state_ages_ns=sorted(set(all_ages)),physical_time_age_pairs=checks,
                        future_commands_used=0,controller_fingerprint=CONTROLLER)
            save(target,record);records.append(record)
            if(number+1)%20==0:print('TB3 reduction',number+1,'/2424',item['id'],flush=True)
        arrays={key:np.asarray([r[field]for r in records],float)for key,field in [('v','material_source_speed_mps'),('e','material_max_error_m'),('joint_v','joint_origin_abs_velocity_rad_s'),('joint_e','joint_max_error_rad')]}
        np.savez_compressed(OUT/'TB3/development.npz',**arrays,lever_m=lever,ids=np.asarray([r['id']for r in records]))
        save(OUT/'TB3/development_index.json',dict(trials=2424,rows=[dict(id=r['id'],sha256=sha(OUT/'TB3/development'/(r['id']+'.json')))for r in records],
             state_age_bins_ms=sorted(set(round(a/1e6,6)for r in records for a in r['evaluated_state_ages_ns'])),
             source_round24_sha256=sha(R24/'TB2/M_correction_once.json'),predictor_sha256=sha(header),
             lever_definition='Configuration-independent triangle upper bounds from frozen joint origins and entire collision materials; identical matrix to deployed geometry. Only upstream entries are nonzero.',
             dataset_sha256=sha(OUT/'TB3/development.npz'),preregistration_sha256=sha(OUT/'TB3/preregistration.json')))
        print('TB3 immutable development reduction2424 complete',flush=True)
    finally:
        if session is not None:session.close();session=None
        archives.clear()


if __name__=='__main__':
    with allocation('Round25 reduce2424 immutable stop trials'):run()
