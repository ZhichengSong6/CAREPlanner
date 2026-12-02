"""CPU-timer sampled instruction heads; unresolved driver symbols stay unresolved."""
import argparse,bisect,collections,json,re,struct,subprocess
from pathlib import Path
from round17_protocol import stage,sha
from run_round8_regression import load,save
from round17_profile_report import subsystem


def symbols(file):
    run=subprocess.run(['nm','-D','-S','-n','--defined-only','--demangle',file],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True)
    out=[]
    for line in run.stdout.splitlines():
        v=line.split(None,3)
        if len(v)==4 and v[2] in ('T','t','W','w'):
            try:out.append((int(v[0],16),int(v[1],16),v[3]))
            except ValueError:pass
    return sorted(out)


def elf_address(file,file_offset):
    try:
        with open(file,'rb') as f:
            header=f.read(64)
            if header[:6]!=b'\x7fELF\x02\x01':return file_offset
            off=struct.unpack_from('<Q',header,32)[0];size,count=struct.unpack_from('<HH',header,54)
            for i in range(count):
                f.seek(off+i*size);v=struct.unpack('<IIQQQQQQ',f.read(56))
                if v[0]==1 and v[2]<=file_offset<v[2]+v[5]:return v[3]+file_offset-v[2]
    except (OSError,ValueError,struct.error):pass
    return file_offset


def run(root):
    folder=stage(root)/'d_profile_cpu';allrows=[]
    for directory in sorted((folder/'stacks').glob('*')):
        if not (directory/'completed.json').exists():continue
        done=load(directory/'completed.json');meta=load(directory/'metadata.json');maps=[]
        for line in (directory/'maps.txt').read_text().splitlines():
            v=line.split(None,5)
            if len(v)<6 or 'x' not in v[1]:continue
            lo,hi=[int(s,16) for s in v[0].split('-')];maps.append((lo,hi,int(v[2],16),v[5]))
        counters=collections.defaultdict(collections.Counter);raw=(directory/'pcs.bin').read_bytes()
        for tid,pc in struct.iter_unpack('QQ',raw):counters[tid][pc]+=1
        cache={};threads=[]
        for tid,addresses in counters.items():
            resolved=collections.Counter();unresolved=collections.Counter();modules=collections.Counter()
            for pc,n in addresses.items():
                match=next((v for v in maps if v[0]<=pc<v[1]),None)
                if match is None:unresolved['unmapped_pc_'+hex(pc)]+=n;continue
                lo,hi,off,path=match;modules[path]+=n;offset=elf_address(path,pc-lo+off)
                if path not in cache:cache[path]=symbols(path)
                syms=cache[path];i=bisect.bisect_right([s[0] for s in syms],offset)-1
                if i>=0 and syms[i][0]<=offset<syms[i][0]+syms[i][1]:resolved[syms[i][2]]+=n
                else:unresolved[Path(path).name+'+'+hex(offset)]+=n
            total=sum(addresses.values());threads.append(dict(tid=tid,samples=total,estimated_cpu_sampled_s=total*.005,
                resolved_samples=sum(resolved.values()),unresolved_samples=sum(unresolved.values()),
                functions_top10=[dict(function=f,samples=n,self_cpu_estimate_ms=n*5.,share_of_all_cpu_samples=n/total,subsystem=subsystem(f)) for f,n in resolved.most_common(10)],
                unresolved_pc_top10=unresolved.most_common(10),module_samples=modules.most_common()))
        record=dict(tag=directory.name,method='POSIX thread CPU clocks,200Hz interrupted RIP sampling; no debugger stop or unwinder in handler. Function totals use matching ELF dynamic-symbol ranges; unavailable private driver functions not invented.',
            completed=done,selection=meta,threads=threads,sampler_sha256=sha(root/'.runtime_tmp/c627_build/cpu_profile/sampler.so'))
        allrows.append(record)
        print(record['tag'],done)
        for t in threads:
            print(t['tid'],t['samples'],'unresolved',t['unresolved_samples'])
            for f in t['functions_top10']:print(f)
    save(folder/'summary.json',dict(records=allrows))

if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('workspace',type=Path);run(p.parse_args().workspace)
