"""Isolated incremental F2 builds; frozen manifests/sources are inputs only."""
import argparse,json,os,shlex,subprocess
from common31 import *
HERE=Path(__file__).resolve().parent

def configure(variant):
    if variant not in ('F2_1','F2_1r1','F2_3','F2_4','F2_5'):raise ValueError(variant)
    import f1_build31 as b
    b.OVERLAY=HERE/'F2_source'/variant
    b.locations=lambda name:(TMP/name,OUT/name)
    return b

def compile_selector(variant):
    b=configure(variant);root,out,tree=b.overlay(variant)
    manifest=json.loads(b.PARENT.read_text())
    base=ROOT/'build/care_confidence_map';recipe=base/'CMakeFiles/trajectory_vbc_selector_temporal_cluster_node.dir'
    flags=dict(l.split(' = ',1)for l in(recipe/'flags.make').read_text().splitlines()if' = 'in l)
    opts=[v for k in('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS')for v in shlex.split(flags[k])]
    unit='trajectory_vbc_selector_temporal_cluster_node.cpp'
    obj=root/'objects'/(unit+'.o');obj.parent.mkdir(parents=True,exist_ok=True)
    command=['/usr/bin/c++','-I'+str(tree/'src/care_confidence_map/include'),'-I'+str(tree/'src/care_velocity_controller/include'),*opts,'-include','pinocchio/fwd.hpp','-MMD','-MF',str(obj.with_suffix('.d')),'-c',str(tree/'src/care_confidence_map/src'/unit),'-o',str(obj)]
    # The main checkout has older generated service headers. Bind the exact
    # original selector's generated C++ ABI, with its archived dependency SHA.
    original=json.loads((STUDY/'viscdf_round24/TB2/native_build/trajectory_vbc_selector_temporal_cluster_node.json').read_text())
    import shutil
    copied=[]
    for file,h in original['source_dependencies'].items():
        src=Path(file)
        if '/devel/.private/care_confidence_map/include/' not in file:continue
        assert src.is_file() and sha(src)==h,file
        rel=file.split('/devel/.private/care_confidence_map/include/',1)[1]
        dst=tree/'generated_include'/rel;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
        copied.append(dict(file=file,sha256=h,copied_to=str(dst)))
    assert copied
    command[1:1]=['-I'+str(tree/'generated_include')]
    save(out/'selector_generated_ABI.json',dict(source_receipt_sha256=sha(STUDY/'viscdf_round24/TB2/native_build/trajectory_vbc_selector_temporal_cluster_node.json'),rows=copied))
    print('F2_COMPILE_SELECTOR',variant,flush=True)
    with(out/(unit+'.compiler.log')).open('w')as log:subprocess.run(command,cwd=base,stdout=log,stderr=subprocess.STDOUT,check=True)
    link=shlex.split((recipe/'link.txt').read_text());old=[p for p in link if p.endswith(unit+'.o')];assert len(old)==1
    link[link.index(old[0])]=str(obj)
    target=root/'native/trajectory_vbc_selector_temporal_cluster_node';temporary=target.with_suffix('.new');target.parent.mkdir(parents=True,exist_ok=True)
    link[link.index('-o')+1]=str(temporary)
    libraries={Path(r['file']).name:r['file']for r in manifest['binaries'].values()if r['file'].endswith('.so')}
    link=[libraries.get(Path(p).name,p)if p.endswith('.so')else p for p in link]
    subprocess.run([*link,'-lcrypto'],cwd=base,check=True);os.replace(temporary,target)
    save(out/'compiled_selector.json',dict(binary=str(target),sha256=sha(target),compile_command=command,link_command=link,original_flags_sha256=sha(recipe/'flags.make'),no_frozen_binary_overwritten=True))
    print('F2_SELECTOR_COMPILED',sha(target),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['seed','planner','selector']);p.add_argument('--variant',default='F2_1');a=p.parse_args();b=configure(a.variant)
    if a.action=='seed':b.seed(a.variant)
    elif a.action=='planner':b.compile_planner(a.variant)
    else:compile_selector(a.variant)
