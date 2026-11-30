"""Build the three E1 processes with the native 611 ABI in an isolated directory."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import hashlib
import json
import shlex
import subprocess

TARGETS = {
    "confidence_map_node": ("care_confidence_map", ["confidence_map_node"]),
    "trajectory_vbc_selector_temporal_cluster_node": ("care_confidence_map", ["trajectory_vbc_selector_temporal_cluster_node"]),
    "trajectory_execution_manager_node": ("egocentric_arm_planner", ["trajectory_execution_manager_node","trajectory_execution_manager"]),
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(workspace, destination):
    checkout = Path(__file__).resolve().parents[2]
    runtime = workspace / "outputs/r1_unknown_task_lookahead_20261117/baseline/fixed/runtime"
    obsolete = str(runtime).replace("r1_unknown_task_lookahead_", "r1_unknown_task_continuation_")
    destination.mkdir(parents=True, exist_ok=True)

    sources = [p for package,units in TARGETS.values() for p in
               [checkout/"src"/package/"src"/(unit+".cpp") for unit in units]]
    sources += [checkout/"src/care_confidence_map/include/care_confidence_map"/s
                for s in ("tracking_safety.hpp","tracking_evidence_grid.hpp","speed_tracking_margin.hpp","stop_interval_refinement.hpp","unified_margin.hpp","unified_reference_audit.hpp","envelope_speed_cap.hpp","reference_phase.hpp","issued_reference_phase.hpp")]
    sources.append(checkout/"src/egocentric_arm_planner/include/egocentric_arm_planner/trajectory_execution_manager.hpp")
    digests={str(p.relative_to(checkout)):sha(p) for p in sources}

    def target(name):
        package, units = TARGETS[name]
        build_dir = runtime / "build" / package
        recipe = build_dir / "CMakeFiles" / (name + ".dir")
        variables = dict(line.split(" = ",1) for line in (recipe/"flags.make").read_text().splitlines()
                         if " = " in line)
        flags = [word for key in ("CXX_DEFINES","CXX_INCLUDES","CXX_FLAGS")
                 for word in shlex.split(variables[key].replace(obsolete,str(runtime)))]
        includes = ["-I" + str(checkout/"src"/p/"include") for p in ("egocentric_arm_planner","care_confidence_map","care_velocity_controller")]
        link = shlex.split((recipe/"link.txt").read_text().replace(obsolete,str(runtime)))
        objects = []
        for unit in units:
            obj = destination/(unit+".o")
            source = checkout/"src"/package/"src"/(unit+".cpp")
            subprocess.run(["/usr/bin/c++", *includes, *flags, "-O2", "-c",str(source),"-o",str(obj)],
                           cwd=build_dir,check=True)
            objects.append(str(obj))
        original = next(i for i,arg in enumerate(link) if arg.endswith("/"+units[0]+".cpp.o"))
        link[original:original+1] = objects
        link[link.index("-o")+1] = str(destination/name)
        subprocess.run([*link,"-lcrypto"],cwd=build_dir,check=True)
        return name,sha(destination/name)

    with ThreadPoolExecutor(max_workers=3) as executor:
        binaries = dict(executor.map(target,TARGETS))
    if any(sha(p)!=digests[str(p.relative_to(checkout))] for p in sources):
        raise RuntimeError("Safety source changed during compilation")
    (destination/"build.json").write_text(json.dumps(dict(binaries=binaries,
        sources=digests),indent=2)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    build(args.workspace.resolve(),args.output.resolve())
