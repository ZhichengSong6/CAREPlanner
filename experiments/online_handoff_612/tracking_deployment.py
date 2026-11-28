"""Install E1 into an individual 611 overlay and pin its native inputs."""
import json
import os
from pathlib import Path
import shutil


def private_directory(path, root):
    if path == root:
        return
    private_directory(path.parent,root)
    if path.is_symlink():
        original=path.resolve(strict=True)
        path.unlink()
        path.mkdir()
        for child in original.iterdir():
            (path/child.name).symlink_to(child)


def install_tracking(runtime,checkout,native,envelope,digest):
    expected=json.loads((native/"build.json").read_bytes())
    for path,sha in expected["sources"].items():
        if digest(checkout/path)!=sha:
            raise ValueError("Compiled E1 source differs from frozen cohort: "+path)
    changed=[]
    for name,sha in expected["binaries"].items():
        if digest(native/name)!=sha:
            raise ValueError("E1 executable differs from native build: "+name)
        package="egocentric_arm_planner" if name=="trajectory_execution_manager_node" else "care_confidence_map"
        for directory in (Path("devel/.private")/package/"lib"/package,Path("devel/lib")/package):
            entry=runtime/directory/name
            private_directory(entry.parent,runtime/"devel")
            tmp=entry.with_suffix(".installing")
            shutil.copy2(native/name,tmp)
            os.replace(tmp,entry)
            changed.append(directory/name)
    # Use the per-window immutable calibration, including its geometry digest.
    destination=runtime/"tracking_envelope.json"
    shutil.copy2(envelope,destination)
    changed.append(Path(destination.name))
    return changed
