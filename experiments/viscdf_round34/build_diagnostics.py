"""Prepare isolated EtP v14 and F0L-KM builds from frozen manifests."""
import difflib
import os
import shutil
import subprocess
import time
from pathlib import Path

from common34 import HERE, OUT, R32, ROOT, STUDY, TMP, read, save, sha

F0L = R32/'c/native_F0L_scope2.json'
V13 = R32/'c/native_EtP_v13.json'
MAP_SRC='src/care_confidence_map/src/confidence_map_node.cpp'
MAP_BIN='devel/lib/care_confidence_map/confidence_map_node'
KM_INIT=r'''
    // Round34 sealed development-only truth injection. No planner reads this input.
    const char* path = std::getenv("CARE_R34_KM_GRID");
    if (!path || !*path || ground_partition_applied_ || grid_points_.size()!=33212 ||
        std::abs(resolution_-.05)>1e-10 || nx_!=38 || ny_!=38 || nz_!=23 ||
        std::abs(x_min_+.95)>1e-10 || std::abs(y_min_+.95)>1e-10 ||
        std::abs(z_min_)>1e-10) {
      ROS_ERROR("[CARE_R34_KM] Missing input or frozen lattice mismatch");
      return false;
    }
    std::ifstream known(path,std::ios::binary);
    std::vector<unsigned char> labels(grid_points_.size());
    known.read(reinterpret_cast<char*>(labels.data()), labels.size());
    if (!known || known.peek()!=std::ifstream::traits_type::eof() ||
        std::any_of(labels.begin(),labels.end(),[](unsigned char v){return v!=1 && v!=2;})) {
      ROS_ERROR("[CARE_R34_KM] Invalid truth lattice labels");
      return false;
    }
    const double initial_stamp=ros::Time::now().toSec();
    std::size_t occupied=0;
    for (std::size_t i=0;i<labels.size();++i) {
      auto& c=grid_points_[i];
      c.occupancy=labels[i]==2 ? 1.f : 0.f;
      c.confidence=1.0f;
      c.last_seen_time=initial_stamp;
      c.test_known_free_confidence=labels[i]==1 ? 1.f : 0.f;
      occupied+=labels[i]==2;
    }
    ROS_INFO_STREAM("[CARE_R34_KM] initial_occ=" << occupied
                    << " initial_free=" << labels.size()-occupied << " initial_unknown=0");
'''


def clone(base, name):
    parent=read(base)
    source=Path(parent['source_tree'])
    target=TMP/name/'tree'
    if not target.exists():
        shutil.copytree(source,target,symlinks=True,
            copy_function=lambda a,b: os.symlink(Path(a).resolve(), b))
    return parent,source,target


def replace_file(path,value):
    new=path.with_suffix(path.suffix+'.new')
    new.write_text(value)
    os.chmod(new,path.stat().st_mode&0o777 if path.exists() else 0o644)
    os.replace(new,path)


def audit(name,base,parent,source,target,files,extra):
    native=dict(parent, source_tree=str(target), changed_sources=dict(parent['changed_sources']))
    rows=[]
    for key in files:
        old=source/key
        new=target/key
        native['changed_sources'][key]=sha(new)
        before=old.read_text() if old.is_file() else ''
        rows.append(dict(path=key,source_sha256=sha(old) if old.is_file() else None,
                         diagnostic_sha256=sha(new),diff=''.join(difflib.unified_diff(
                         before.splitlines(keepends=True),new.read_text().splitlines(keepends=True)))))
    native.update(extra)
    for path,digest in parent['changed_sources'].items():
        if path not in files and sha(target/path)!=digest:
            raise RuntimeError('Unapproved diagnostic source change '+path)
    native['binaries']=dict(native['binaries'])
    out=OUT/'c'/f'native_{name}.json'
    save(out,native)
    save(OUT/'DA'/f'{name}.json',dict(parent_sha256=sha(base),candidate_manifest_sha256=sha(out),
          diff=rows,frozen_changes_outside_scope=0,qualification='offline',wall_ns=time.time_ns()))
    return out


def etp():
    parent,source,target=clone(V13,'EtP14')
    draft=TMP.parent/'viscdf_round33/EtP14_gain_overlay'
    rel='src/care_visibility_cdf/scripts/'
    files=[]
    for entry in read(STUDY/'viscdf_round33/ETP/v14_draft_gain_only.json')['files']:
        name=entry['file']
        f=draft/name
        if sha(f)!=entry['overlay_sha256']:
            raise RuntimeError('Round33 replay candidate changed')
        text=f.read_text()
        if name=='etp_policy.py':
            anchor='                prepare_gain(poses)\n'
            if text.count(anchor)!=1:
                raise RuntimeError('EtP gain call site differs')
            text=text.replace(anchor,anchor+"                emit('gain_batch_completed', count=len(poses))\n")
        replace_file(target/rel/name,text)
        files.append(rel+name)
    base=target.parent
    native=base/'native'
    native.mkdir(exist_ok=True)
    planner=native/'local_sparse_scp_planner_node'
    original=source.parent/'native/local_sparse_scp_planner_node'
    if not planner.exists():
        planner.symlink_to(original)
    cache=base/'native_geometry'
    cache.mkdir(exist_ok=True)
    config=dict(EtP_native_cache=str(cache),round26_EtP_version='v14',EtP_geometry_library=None,
                EtP_diagnostic_only=False,EtP_gain_batch_events=True)
    out=audit('EtP_v14',V13,parent,source,target,files,config)
    print('ETP14_BUILD',sha(out),flush=True)


def km():
    parent,source,target=clone(F0L,'KM')
    original=(source/MAP_SRC).read_text()
    anchor='    applyConfiguredTestKnownFreePoints();\n'
    if original.count(anchor)!=1 or '#include <fstream>' not in original:
        raise RuntimeError('Unrecognized frozen initialization source')
    replace_file(target/MAP_SRC,original.replace(anchor,anchor+KM_INIT))
    recipe=STUDY/'viscdf_round24/TB2/native_build/confidence_map_node.json'
    command=read(recipe)
    assert sha(source/MAP_SRC)==command['source_sha256']
    base=target.parent
    objects=base/'objects'
    native=base/'native'
    objects.mkdir(exist_ok=True)
    native.mkdir(exist_ok=True)
    obj=objects/'confidence_map_node.o'
    binary=native/'confidence_map_node'
    build=command['compile_command']+['-c',str(target/MAP_SRC),'-o',str(obj)]
    subprocess.run(build,check=True)
    link=[str(obj) if k.endswith('/confidence_map_node.o') else k for k in command['link_command']]
    link[link.index('-o')+1]=str(binary)
    link.append('-lcrypto')
    subprocess.run(link,check=True)
    planner=native/'local_sparse_scp_planner_node'
    if not planner.exists():
        planner.symlink_to(source.parent/'native/local_sparse_scp_planner_node')
    updated=dict(parent['binaries'])
    updated[MAP_BIN]=dict(file=str(binary),sha256=sha(binary))
    config=dict(binaries=updated)
    # Preserve the same F0L route in the deployment harness.
    config.update(mode='F0L', known_map_diagnostic=True)
    out=audit('F0L_KM',F0L,parent,source,target,[MAP_SRC],config)
    save(OUT/'DA/KM_compile.json',dict(command=build,link=link,receipt_sha256=sha(recipe),
                 binary_sha256=sha(binary),wall_ns=time.time_ns()))
    print('KM_BUILD',sha(out),flush=True)


if __name__=='__main__':
    import sys
    {'etp':etp,'km':km}[sys.argv[1]]()
