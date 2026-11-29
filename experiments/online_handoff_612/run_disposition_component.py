"""Exercise the production C3 planner object under a fresh loopback-only ROS master."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import tempfile
import time
from xmlrpc.client import ServerProxy


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(source, native, runtime, output, fixture=None):
    planner = "local_sparse_scp_planner.cpp"
    package = source / "src/egocentric_arm_planner"
    if digest(native / planner) != digest(package / "src" / planner):
        raise ValueError("The source tree does not match the compiled production planner")
    build_dir = runtime / "build/egocentric_arm_planner"
    target = build_dir / "CMakeFiles/local_sparse_scp_planner_node.dir"
    settings = {}
    for line in (target / "flags.make").read_text().splitlines():
        name, eq, value = line.partition("=")
        if eq:
            settings[name.strip()] = value.strip()
    obsolete = str(runtime).replace("r1_unknown_task_lookahead_20261117", "r1_unknown_task_continuation_20261117")
    flags = [arg for name in ("CXX_DEFINES", "CXX_INCLUDES", "CXX_FLAGS")
             for arg in shlex.split(settings[name].replace(obsolete, str(runtime)))]
    fixture = fixture or source / "scripts/test_phase_e_replacement_disposition_component.cpp"
    obj = output / "disposition_fixture.o"
    exe = output / "disposition_fixture"
    with (output / "build.log").open("w") as log:
        subprocess.run(["/usr/bin/c++", "-I" + str(package / "include"), *flags, "-O0", "-g0",
                        "-c", str(fixture), "-o", str(obj)], cwd=build_dir, stdout=log, stderr=log, check=True)
        linking = shlex.split((target / "link.txt").read_text())
        for i, arg in enumerate(linking):
            if arg.startswith("CMakeFiles/local_sparse_scp_planner_node.dir/src/") and arg.endswith(".cpp.o"):
                linking[i] = str(obj if arg.endswith("/local_sparse_scp_planner_node.cpp.o") else native / Path(arg).name)
        linking[linking.index("-o") + 1] = str(exe)
        subprocess.run(linking, cwd=build_dir, stdout=log, stderr=log, check=True)
    return exe


def descendant(pid, ancestor):
    while pid > 1 and pid != ancestor:
        path = Path("/proc") / str(pid) / "status"
        if not path.exists():
            return False
        pid = int(next(line.split()[1] for line in path.read_text().splitlines() if line.startswith("PPid:")))
    return pid == ancestor


def exercise(exe, native, fixture, receipt, covered=None):
    # Start and verify our own master before the fixture can publish anything.
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    uri = "http://127.0.0.1:" + str(port)
    with tempfile.TemporaryDirectory(prefix="care_disposition_ros_") as private:
        env = dict(os.environ, ROS_MASTER_URI=uri, CARE_COMPONENT_MASTER=uri, ROS_IP="127.0.0.1",
                   ROS_HOME=private, ROS_LOG_DIR=private, ROS_NAMESPACE="/care_component_fixture")
        env.pop("ROS_HOSTNAME", None)
        with (exe.parent / "private_master.log").open("w") as log:
            proc = subprocess.Popen(["roscore", "-p", str(port)], env=env, stdout=log, stderr=log)
            try:
                deadline = time.monotonic() + 15.
                while time.monotonic() < deadline and proc.poll() is None:
                    try:
                        with ServerProxy(uri) as proxy:
                            code, _, pid = proxy.getPid("/care_component_fixture")
                        if code == 1 and descendant(pid, proc.pid):
                            break
                    except OSError:
                        pass
                    time.sleep(.1)
                else:
                    raise RuntimeError("could not verify the newly started private master")
                result = subprocess.run([str(exe)], env=env, text=True, capture_output=True, timeout=20)
                output = result.stdout + result.stderr
                (exe.parent / "fixture.log").write_text(output)
                if result.returncode:
                    raise RuntimeError(output[-2000:])
            finally:
                if proc.poll() is None:
                    proc.send_signal(signal.SIGINT)
                    try:
                        proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
    observed = [dict(piece.split("=", 1) for piece in row[len("OBSERVED "):].split() if "=" in piece)
                for row in output.splitlines() if row.startswith("OBSERVED ")]
    receipt.parent.mkdir(parents=True, exist_ok=True)
    receipt.write_text(json.dumps(dict(passed=True, scope="synthetic native component, independent of ROS simulation release denominator",
        master_uri=uri, fresh_private_master_pid=pid, fixture_sha256=digest(fixture),
        planner_header_sha256=digest(fixture.parents[1] / "src/egocentric_arm_planner/include/egocentric_arm_planner/local_sparse_scp_planner.hpp"),
        covered=covered or ["five distinct signed requests with duplicate and reordered callbacks", "formal continuation and subsequent smooth request",
                 "live obligation change wakes a blocked continuation once", "missing, wrong-token and wrong-blocker proof cannot terminate",
                 "matching proof terminates and suppresses the next plan", "cannot acknowledge HOLD until measured speed is low"],
        planner_source_sha256=digest(native / "local_sparse_scp_planner.cpp"),
        planner_object_sha256=digest(native / "local_sparse_scp_planner.cpp.o"),
        fixture_binary_sha256=digest(exe), observed=observed), indent=2) + "\n")
    print("PASS", receipt, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-build", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--fixture", choices=("disposition", "final-failure"), default="disposition")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--build-only", action="store_true")
    action.add_argument("--run-only", action="store_true")
    args = parser.parse_args()
    source = Path(__file__).resolve().parents[2]
    folder = args.output.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    native = args.native_build.resolve()
    fixture = source / "scripts/test_phase_e_replacement_disposition_component.cpp"
    covered = None
    if args.fixture == "final-failure":
        fixture = source / "scripts/test_phase_e_final_failure_component.cpp"
        covered = ["real final verification callbacks for start continuity, mixed GCDF, VBC, wrist, state and protocol",
                   "actual timer and first delivered CDF query within two wall seconds for start_continuity",
                   "held pending evidence grants no motion and remains visible in the independent progress clock",
                   "matching evidence wait reused, named terminal retained, already committed execution cannot schedule"]
    if not args.run_only:
        build(source, native, args.runtime.resolve(), folder, fixture)
    if not args.build_only:
        exercise(folder / "disposition_fixture", native, fixture, args.receipt.resolve(), covered)
