"""Isolated F1 source/build artifacts; frozen production files are read-only inputs."""
import argparse,copy,difflib,shlex,shutil,subprocess
from common31 import *
HERE=Path(__file__).resolve().parent
OVERLAY=HERE/'F1_source'
PARENT=OUT/'c/native_F0L_scope2.json'
def locations(variant):
    assert variant in('F1','F1prime')
    return TMP/variant,OUT/variant
def seed(variant):
    root,out=locations(variant);m=json.loads(PARENT.read_text());source=Path(m['source_tree']);tree=root/'tree'
    if(out/'seed.json').exists():raise RuntimeError('Source seed already exists; never reset developed files')
    rows=[]
    for relative,h in m['changed_sources'].items():
        src=source/relative;dest=tree/relative;assert sha(src)==h;assert under(dest,tree)
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dest);assert sha(dest)==h
        rows.append(dict(file=relative,sha256=h))
    save(out/'seed.json',dict(parent_manifest_sha256=sha(PARENT),tree=str(tree),rows=rows,model='V1',frozen_sources_changed=False,wall_ns=time.time_ns()))
    print('F1_SOURCE_SEEDED',variant,len(rows),flush=True)
def overlay(variant):
    root,out=locations(variant);tree=root/'tree';assert(out/'seed.json').exists();m=json.loads(PARENT.read_text());original=Path(m['source_tree']);rows=[]
    for src in sorted(OVERLAY.rglob('*')):
        if not src.is_file()or '__pycache__'in src.parts:continue
        rel=src.relative_to(OVERLAY);assert rel.parts[0]in('src','scripts');dest=tree/rel;dest.parent.mkdir(parents=True,exist_ok=True)
        if dest.exists()and dest.is_symlink():raise RuntimeError('Never write through a source symlink')
        shutil.copyfile(src,dest);dest.chmod(src.stat().st_mode)
        before=original/rel;text=before.read_text()if before.exists()else''
        diff=''.join(difflib.unified_diff(text.splitlines(True),src.read_text().splitlines(True),fromfile='F0/'+str(rel),tofile=variant+'/'+str(rel)))
        proof=out/'diffs'/(str(rel)+'.diff');proof.parent.mkdir(parents=True,exist_ok=True);proof.write_text(diff)
        rows.append(dict(file=str(rel),parent_sha256=sha(before)if before.exists()else None,sha256=sha(dest),diff=str(proof),diff_sha256=sha(proof)))
    assert rows,'No F1 intervention sources supplied'
    save(out/'overlay.json',dict(rows=rows,parent_manifest_sha256=sha(PARENT),source_overlay_sha256=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()))
    return root,out,tree
def compile_planner(variant):
    scratch();root,out,tree=overlay(variant);m=json.loads(PARENT.read_text());base=ROOT/'build/egocentric_arm_planner';recipe=base/'CMakeFiles/local_sparse_scp_planner_node.dir'
    # Textually included native implementation units are deployment dependencies,
    # not entries in the older source-extension manifest. Preserve exact bytes.
    includes_receipt=[]
    for name in ('native_view_preview.inc','aligned_view_preview.inc'):
        relative=Path('src/egocentric_arm_planner/src')/name
        source=Path(m['source_tree'])/relative;destination=tree/relative
        assert source.exists();shutil.copy2(source,destination)
        includes_receipt.append(dict(file=str(source),sha256=sha(source),copied_to=str(destination)))
    save(out/'included_native_units.json',dict(rows=includes_receipt))
    flags=dict(l.split(' = ',1)for l in(recipe/'flags.make').read_text().splitlines()if' = 'in l)
    options=[v for k in('CXX_DEFINES','CXX_INCLUDES','CXX_FLAGS')for v in shlex.split(flags[k])]
    includes=['-I'+str(tree/'src'/p/'include')for p in('egocentric_arm_planner','care_confidence_map','care_collision_cdf','arm_model','arm_trajectory','care_velocity_controller')]+['-I'+str(tree/'src/third_party/piqp/include')]
    link=shlex.split((recipe/'link.txt').read_text());old=[p for p in link if p.startswith('CMakeFiles/local_sparse_scp_planner_node.dir/src/')and p.endswith('.o')];assert len(old)==3
    objdir=root/'objects';objdir.mkdir(parents=True,exist_ok=True);objects=[];commands=[]
    for item in old:
        unit=Path(item).name[:-2];src=tree/'src/egocentric_arm_planner/src'/unit;assert src.exists();dest=objdir/(unit+'.o');dep=dest.with_suffix('.d')
        command=['/usr/bin/c++',*includes,*options,*(['-include','pinocchio/fwd.hpp']if unit=='local_sparse_scp_planner.cpp'else[]),'-MMD','-MF',str(dep),'-c',str(src),'-o',str(dest)]
        print('F1_COMPILE',variant,unit,flush=True)
        with(out/(unit+'.compiler.log')).open('w')as log:subprocess.run(command,cwd=base,stdout=log,stderr=subprocess.STDOUT,check=True)
        objects.append(str(dest));commands.append(command)
    at=link.index(old[0]);link=[p for p in link if p not in old];link[at:at]=objects
    native=root/'native';native.mkdir(exist_ok=True);binary=native/'local_sparse_scp_planner_node';temporary=binary.with_suffix('.new');link[link.index('-o')+1]=str(temporary)
    libraries={Path(r['file']).name:r['file']for r in m['binaries'].values()if r['file'].endswith('.so')}
    link=[libraries.get(Path(p).name,p)if p.endswith('.so')else p for p in link]
    subprocess.run([*link,'-lcrypto','/opt/ros/noetic/lib/x86_64-linux-gnu/libhpp-fcl.so','-pthread'],cwd=base,check=True);os.replace(temporary,binary)
    save(out/'compiled.json',dict(binary=str(binary),sha256=sha(binary),compile_commands=commands,link_command=link,original_flags_sha256=sha(recipe/'flags.make'),original_link_recipe_sha256=sha(recipe/'link.txt'),model='V1',no_frozen_binary_overwritten=True))
    print('F1_PLANNER_COMPILED',variant,sha(binary),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['seed','compile']);p.add_argument('--variant',choices=['F1','F1prime'],default='F1');a=p.parse_args();seed(a.variant)if a.action=='seed'else compile_planner(a.variant)
