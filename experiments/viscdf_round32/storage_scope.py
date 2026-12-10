"""Round27 step1: exact authorized raw-file retirement, never broad cleanup.

Only the existing TBX raw manifest and already replayed normal paper windows
are eligible. Paper inputs, anomalous windows, checkpoints and frozen files
are excluded. Intent hashes precede every unlink; retirement is irreversible.
"""
import argparse,collections,json,os,shutil,time,zipfile
from pathlib import Path
from round26_common import ROOT,OUT,STUDY,R24,R25,save,sha
from paper_bundle import KEEP,PROTECTED25
from revision_a import verify_frozen

NEW=STUDY/'viscdf_round32'
BASE=NEW/'disk'
EXPLICIT_PROTECTED={'c636ra002e2retry1','c636fl025e1','c636rg019e1','c636etp010e1','c636etp010e1retry1'}

def files(base):
    return [p for p in base.rglob('*')if p.is_file()and not p.is_symlink()]if base.exists()else []

def verify_TB_checkpoints():
    d=json.loads((OUT/'TBX/stopped_checkpoints.json').read_text())
    base=R25/'TB_D2/filled/trials'
    for row in d['checkpoint_rows']:
        if sha(base/row['file'])!=row['sha256']:raise RuntimeError('Stopped TB checkpoint changed')
    return len(d['checkpoint_rows'])

def protected():
    manifest=OUT/'PKG/v0/manifest.json';data=json.loads(manifest.read_text())
    if len(data['inputs'])!=1055:raise RuntimeError('Expected the existing1055 protected paper inputs')
    rows=data['inputs']+[dict(file=str(manifest),sha256=sha(manifest))]
    f=verify_frozen()
    rows+=f['generator_sources']+[r for s in f['scene_assets']for r in s['files']]
    for p in files(OUT/'DR/revision_A')+files(NEW/'STOP15'):
        rows.append(dict(file=str(p),sha256=sha(p)))
    for mode in('F0L','AV-R','AV-G','AV-RG'):
        p=OUT/'c'/('native_'+mode+'_scope2.json');d=json.loads(p.read_text())
        rows.append(dict(file=str(p),sha256=sha(p)))
        rows += [dict(file=str(Path(d['source_tree'])/rel),sha256=h)for rel,h in d['changed_sources'].items()]
        rows += [dict(file=r['file'],sha256=r['sha256'])for r in d['binaries'].values()]
    by={r['file']:r for r in rows}
    for r in by.values():
        if sha(r['file'])!=r['sha256']:raise RuntimeError('Protected input changed: '+r['file'])
    return list(by.values())

def normal_candidates():
    candidates={};papers=[];excluded=[]
    for dirname in('round25','round26'):
        rn=int(dirname[5:]);root=STUDY/('viscdf_round'+str(rn))
        for packet in sorted((OUT/'paper_windows'/dirname).glob('*.zip')):
            tag=packet.stem;folder=root/'windows'/tag
            why=[]
            if tag in EXPLICIT_PROTECTED or(rn==25 and tag in PROTECTED25):why.append('explicit anomalous-window protection')
            if any((folder/n).exists()for n in('diagnostic_abort.json','recording_anomaly.json','postprocessing_failure.json','protected_raw_retention.json')):why.append('anomaly evidence')
            if(root/'ST/marker_moves'/(tag+'.json')).exists():why.append('archived facility marker')
            rp=folder/'result.json';qp=folder/'record_qualification.json';proof=packet.with_suffix('.replay.json')
            if not all(p.exists()for p in(rp,qp,proof,folder/'paper_retirement.json')):why.append('missing prior qualified retirement/replay')
            if why:excluded.append(dict(tag=tag,reasons=why));continue
            result=json.loads(rp.read_text());q=json.loads(qp.read_text());replay=json.loads(proof.read_text())
            if not result['valid']or not result['safety_pass']or not q['qualified']or not replay['passed']:raise RuntimeError('Non-normal paper window '+tag)
            if replay['package_sha256']!=sha(packet):raise RuntimeError('Paper packet changed '+tag)
            if not result['reached']:
                cause=root/'failure_causes'/(tag+'.json')
                if not cause.exists()or not json.loads(cause.read_text()).get('checked'):raise RuntimeError('Unattributed unreached window '+tag)
            papers.append(dict(tag=tag,packet=str(packet),sha256=sha(packet),replay=str(proof),replay_sha256=sha(proof)))
            raw=[p for p in files(folder)if not(p.parent==folder and(p.name in KEEP or p.suffix=='.json'))]
            for base in(root/'CF'/tag,root/'current_retention'/tag,root/'contacts'/tag):raw+=files(base)
            run=Path(result['raw_run_directory']);rt=run.parents[3]
            for base in(run,rt/'logs/c5_5_vbc_gcdf_regime'/run.parent.name,rt/'outputs/cdf_model_ab'/(tag+'_ros_logs')):raw+=files(base)
            raw += [p for p in rt.glob('*live_'+tag+'.zip')if p.is_file()and not p.is_symlink()]
            for p in raw:
                if p.suffix=='.json'or any('checkpoint'in v.lower()for v in p.parts):continue
                candidates[str(p)]=dict(file=str(p),category='normal_window_residual',tag=tag)
    return candidates,papers,excluded

def make_plan():
    if(BASE/'deletion_completed.json').exists():raise RuntimeError('Never repeat a completed retirement')
    before=protected();protect={r['file']for r in before};protect_inodes={(Path(r['file']).stat().st_dev,Path(r['file']).stat().st_ino)for r in before}
    tb=json.loads((OUT/'TBX/final.json').read_text());candidates={r['file']:dict(r,category='TB_raw')for r in tb['raw_files']}
    normal,papers,excluded=normal_candidates();candidates.update(normal);rows=[];skipped=[]
    for name,row in sorted(candidates.items()):
        p=Path(name)
        if not p.exists():continue
        if p.is_symlink()or not p.is_file()or not str(p).startswith(str(ROOT)+'/'):raise RuntimeError('Unexpected raw-file path')
        st=p.stat();key=(st.st_dev,st.st_ino)
        if name in protect or key in protect_inodes:
            skipped.append(dict(file=name,reason='Protected paper/frozen input or its shared inode'));continue
        if any('checkpoint'in v.lower()for v in p.parts):raise RuntimeError('Checkpoint is never raw retirement')
        digest=sha(p)
        if row.get('sha256')and row['sha256']!=digest:raise RuntimeError('TB raw differs from retained manifest')
        rows.append(dict(row,sha256=digest,bytes=st.st_size,allocated_bytes=st.st_blocks*512,dev=st.st_dev,ino=st.st_ino,nlink=st.st_nlink))
    wanted={r['file']:r for r in rows};inodes={};total=0;categories=collections.Counter();aliases={}
    for base,dirs,names in os.walk(str(ROOT),followlinks=False):
        dirs[:]=[d for d in dirs if not Path(base,d).is_symlink()]
        for name in names:
            p=Path(base,name)
            try:
                if p.is_symlink():continue
                st=p.stat()
            except OSError:continue
            key=(st.st_dev,st.st_ino)
            if key not in inodes:
                inodes[key]=dict(allocated=st.st_blocks*512,nlink=st.st_nlink,seen=0,category='other_protected_or_out_of_scope')
            v=inodes[key];v['seen']+=1
            if str(p)in wanted:
                aliases.setdefault(key,[]).append(str(p));v['category']=wanted[str(p)]['category']
            if str(p)in protect:v['category']='paper1055_or_frozen_inputs'
    for key,v in inodes.items():
        total+=v['allocated'];categories[v['category']]+=v['allocated']
    releasable=collections.Counter()
    for key,paths in aliases.items():
        v=inodes[key]
        if len(paths)==v['nlink']:releasable[wanted[paths[0]]['category']]+=v['allocated']
    value=dict(wall_ns=time.time_ns(),project_unique_file_allocated_bytes=total,categories=dict(categories),releasable_allocated_by_category=dict(releasable),files=rows,protected_inputs=before,papers=papers,excluded_paper_windows=excluded,protected_candidates_skipped=skipped,TB_trials=2424,TB_checkpoint_trials_preserved=1600,irreversible=True,authority='User Round27 step1(a)(b): raw TB2424 and residual raw of already checked normal paper windows only; no scope expansion.',max_step_seconds=3600)
    save(BASE/'deletion_plan.json',value)
    # Preserve the counterexample tables, summary, original raw SHA inventory and checkpoints.
    archive=BASE/'TB_evidence';archive.mkdir(parents=True,exist_ok=True)
    for p in [OUT/'TBX/final.json',OUT/'TBX/stopped_checkpoints.json']+files(OUT/'TBX/counterexamples'):
        dest=archive/p.name
        if not dest.exists():shutil.copyfile(p,dest)
        if sha(dest)!=sha(p):raise RuntimeError('TB evidence copy differs')
    print(json.dumps(dict(project_file_GB=total/1e9,categories_GB={k:v/1e9 for k,v in categories.items()},releasable_GB={k:v/1e9 for k,v in releasable.items()},files=len(rows),normal_windows=len(papers),skipped_protected=len(skipped))),flush=True)
    return value

def apply():
    plan=json.loads((BASE/'deletion_plan.json').read_text())
    if(BASE/'deletion_completed.json').exists():raise RuntimeError('Retirement already completed')
    if time.time_ns()-plan['wall_ns']>3600*10**9:raise RuntimeError('Retirement plan expired')
    checkpoint_count=verify_TB_checkpoints()
    for row in plan['protected_inputs']:
        if sha(row['file'])!=row['sha256']:raise RuntimeError('Protected input changed before unlink')
    for row in plan['files']:
        p=Path(row['file']);s=p.stat()
        if(s.st_dev,s.st_ino,s.st_size)!=(row['dev'],row['ino'],row['bytes'])or sha(p)!=row['sha256']:raise RuntimeError('Raw file changed before unlink')
    save(BASE/'deletion_begin.json',dict(wall_ns=time.time_ns(),plan_sha256=sha(BASE/'deletion_plan.json'),files=len(plan['files']),irreversible=True))
    with(BASE/'deleted.jsonl').open('x')as ledger:
        for row in plan['files']:
            Path(row['file']).unlink();ledger.write(json.dumps(dict(row,deleted_wall_ns=time.time_ns()))+'\n')
        ledger.flush();os.fsync(ledger.fileno())
    for row in plan['protected_inputs']:
        if sha(row['file'])!=row['sha256']:raise RuntimeError('Protected input changed after raw retirement')
    if verify_TB_checkpoints()!=checkpoint_count:raise RuntimeError('TB checkpoint count changed')
    save(BASE/'deletion_completed.json',dict(wall_ns=time.time_ns(),plan_sha256=sha(BASE/'deletion_plan.json'),files=len(plan['files']),protected_inputs_unchanged=True,protected_inputs=len(plan['protected_inputs']),TB_checkpoints_and_counterexamples_retained=True,verified_TB_checkpoints=checkpoint_count,irreversible=True))
    print('Authorized raw retirement completed; all protected inputs unchanged',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['plan','apply']);a=p.parse_args();{'plan':make_plan,'apply':apply}[a.action]()
