"""Retain actual smoke-open inputs; partial coverage never becomes qualification."""
import subprocess
from round26_common import *
from open_dependencies import collect

def historical_copy(path,expected):
    p=Path(path)
    if sha(p)==expected:return dict(current_bytes_match=True)
    if WORKTREE not in p.parents:return dict(current_bytes_match=False,history_copy=None)
    rel=str(p.relative_to(WORKTREE))
    commits=subprocess.check_output(['git','rev-list','HEAD','--',rel],cwd=WORKTREE,text=True).splitlines()
    for commit in commits:
        r=subprocess.run(['git','show',commit+':'+rel],cwd=WORKTREE,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
        if r.returncode or hashlib.sha256(r.stdout).hexdigest()!=expected:continue
        target=OUT/'DEPS/source_versions'/(expected+p.suffix);target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():target.write_bytes(r.stdout)
        assert sha(target)==expected
        return dict(current_bytes_match=False,history_copy=str(target),history_copy_sha256=expected,git_commit=commit)
    return dict(current_bytes_match=False,history_copy=None)

def run():
    paths={};profiles=[];missing=[];history=[]
    for folder in sorted((OUT/'windows').glob('c638sm*')):
        receipt=folder/'smoke_result.json'
        if not receipt.exists():continue
        prior=json.loads(receipt.read_text());old={r['file']:r for r in prior['dependencies']['static_inputs']}
        probe=OUT/'DEPS/reanalysis'/folder.name;probe.mkdir(parents=True,exist_ok=True)
        if not(probe/'prepared.json').exists():(probe/'prepared.json').write_bytes((folder/'prepared.json').read_bytes())
        if not(probe/'file_opens').exists():(probe/'file_opens').symlink_to(folder/'file_opens',target_is_directory=True)
        new=collect(probe);profiles.append(dict(tag=folder.name,mode=prior['mode'],scene=prior['scene'],smoke_qualified=prior['qualified'],
            original_smoke_receipt_sha256=sha(receipt),reanalysis=new['opened_files'],reanalysis_sha256=new['opened_files_sha256'],
            missing_static=new['missing_static_inputs'],unresolved_successes=len(new['unresolved_successes'])))
        for r in new['static_inputs']:
            row=dict(r);observed=old.get(r['file'])
            if observed:
                row['sha256']=observed['sha256'];row['bytes']=observed['bytes']
                row['hash_scope']='Original smoke post-shutdown inventory, before subsequent authorized helper repairs'
                if r['sha256']!=row['sha256']:
                    retained=historical_copy(r['file'],row['sha256']);row.update(retained);history.append(dict(file=r['file'],observed_sha256=row['sha256'],**retained))
            else:row['hash_scope']='Newly decoded exec dependency; frozen binary/current unmodified interpreter and library bytes'
            key=(row['file'],row['sha256']);paths[key]=row
        missing.extend(new['missing_static_inputs'])
    rows=sorted(paths.values(),key=lambda r:(r['file'],r['sha256']));unique=set();allocated=0
    for row in rows:
        p=Path(row['file'])
        if p.exists():
            s=p.stat();key=(s.st_dev,s.st_ino)
            if key not in unique:unique.add(key);allocated+=s.st_blocks*512
    target=OUT/'DEPS/actual_opened_inputs.json'
    save(target,dict(qualified=False,partial=True,profiles=profiles,rows=rows,logical_path_version_count=len(rows),
        logical_bytes=sum(r['bytes']for r in rows),unique_existing_allocated_bytes=allocated,
        missing_static=sorted(set(missing)),changed_helper_versions=history,
        required_profiles=16,qualified_profiles=0,distinct_observed_profiles=len({(p['mode'],p['scene'])for p in profiles}),
        missing='Other15 deployment configurations and complete GEN metric-program coverage; no smoke passed. No qualification inferred from dependency extraction.'))
    protected=sorted({r['file']for r in rows}|{r['history_copy']for r in history if r.get('history_copy')})
    save(OUT/'DEPS/whitelist_extension.json',dict(authority='Round28 section0.3 actual deployment dependencies; no deletion authorized by this record',
        parent_whitelist_sha256=sha(R27/'revision_C/whitelist_authority.json'),inventory_sha256=sha(target),
        protected_paths=protected,read_before_any_future_cleanup=True,paths_outside_project_never_delete=True,
        source_version_history_retained=True,qualification_complete=False))
    print('Partial actual-open dependencies retained',len(rows),'path/versions;',len(profiles),'attempts,1 of16 configurations,0 qualified',flush=True)

if __name__=='__main__':
    with allocation('Round28 actual-open dependency retention inventory, no Gazebo'):run()
