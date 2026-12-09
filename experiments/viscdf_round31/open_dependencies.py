"""Successful strace file opens: immutable inputs versus produced evidence."""
import ast,re,stat
from round26_common import *

def collect(folder):
    folder=Path(folder);record=json.loads((folder/'prepared.json').read_text());private=Path(record['folder'])
    seen={};failed=0;unresolved=[]
    for trace in sorted((folder/'file_opens').glob('trace.*')):
        pending=None
        for line in trace.read_text(errors='replace').splitlines():
            if '<unfinished ...>'in line:
                pending=line.split('<unfinished ...>',1)[0];continue
            if '<... 'in line and ' resumed>'in line and pending is not None:
                line=pending+line.split(' resumed>',1)[1];pending=None
            if not re.search(r'\b(?:open|openat|openat2|creat|syscall_0x1b5|execve|execveat)\(',line):continue
            executed=bool(re.search(r'\bexecve(?:at)?\(',line))
            result=re.search(r'\)\s+=\s*(-?\d+)(?:<([^>]+)>)?',line)
            if result is None:continue
            if int(result[1])<0:failed+=1;continue
            names=re.findall(r'"(?:\\.|[^"\\])*"',line)
            actual=result[2]
            try:logical=ast.literal_eval(names[0])if names else actual
            except (ValueError,SyntaxError):logical=None
            if logical is None:
                unresolved.append(dict(trace=str(trace),line=line));continue
            if actual is None:
                if logical.startswith('/'):actual=logical
                else:
                    cwd=re.search(r'AT_FDCWD<([^>]+)>',line)
                    if cwd:actual=str(Path(cwd[1])/logical)
            if actual is None:
                unresolved.append(dict(trace=str(trace),line=line));continue
            actual=actual.replace(' (deleted)','');path=Path(actual)
            write=bool(re.search(r'\bO_(?:WRONLY|RDWR|CREAT|TMPFILE)\b',line))
            row=seen.setdefault(actual,dict(file=actual,logical_names=set(),opened_read=False,opened_write=False,executed=False,process_traces=set()))
            row['logical_names'].add(logical);row['process_traces'].add(trace.name)
            row['opened_write']|=write;row['opened_read']|=not write
            row['executed']|=executed
    rows=[];static=[];missing_inputs=[]
    for name,row in sorted(seen.items()):
        p=Path(name);row['logical_names']=sorted(row['logical_names']);row['process_traces']=sorted(row['process_traces'])
        generated=(str(p).startswith(str(OUT)+'/')or any(x in p.parts for x in('logs','scratch','receipts','runs','evidence','versions','__pycache__'))
            or (str(p).startswith(str(private)+'/')and ('outputs'in p.parts or p.suffix in('.bag','.active','.zip')))
            or str(p).startswith((str(ROOT.parents[1]/'.ros')+'/',str(ROOT.parents[1]/'.gazebo')+'/')))
        if str(p).startswith(('/proc/','/sys/','/dev/')):role='virtual_or_device'
        elif generated or row['opened_write']:role='produced_runtime_evidence'
        else:role='deployment_input'
        row['role']=role;row['exists_after_shutdown']=p.exists();row['sha256']=None;row['bytes']=None
        if role!='virtual_or_device'and p.is_file():
            row['sha256']=sha(p);row['bytes']=p.stat().st_size
            if role=='deployment_input':static.append(dict(file=str(p),sha256=row['sha256'],bytes=row['bytes'],external_to_project=not(str(p).startswith(str(ROOT)+'/'))))
        elif role=='deployment_input'and not p.is_dir():missing_inputs.append(name)
        rows.append(row)
    target=folder/'opened_files.json';save(target,dict(rows=rows,successful_paths=len(rows),failed_search_opens=failed,
        unresolved_successes=unresolved,missing_static_inputs=missing_inputs,
        scope='Every completed successful open/create/exec observed from launch with strace-ff-yy. Static read/executable dependencies are protected; produced evidence follows the user raw/core retention contract. Virtual devices and proc/sys entries have no stable file SHA.'))
    return dict(opened_files=str(target),opened_files_sha256=sha(target),static_inputs=static,
        missing_static_inputs=missing_inputs,unresolved_successes=unresolved)
