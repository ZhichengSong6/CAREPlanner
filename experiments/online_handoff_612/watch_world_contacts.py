#!/usr/bin/env python3
"""Attach a passive subscriber to an existing case014 Gazebo process."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time
import xml.etree.ElementTree as ET


TAGS = re.compile(r"c617(?:bt(?:clean)?|g2(?:clean)?|g5final)(?:empty|clutter)[123](?:retry[12])?")


def awaiting_first_packet(folder, elapsed_s):
    # A Gazebo client can acknowledge Subscribe before the new world's master
    # has connected it to a publisher. Empty contact frames still carry time.
    if elapsed_s < 8.0:
        return False
    journal = folder / "contacts.pbstream"
    return not journal.is_file() or journal.stat().st_size == 0


def owner(workspace):
    pids = subprocess.run(["pgrep", "-x", "gzserver"], capture_output=True, text=True).stdout.split()
    for pid in pids:
        proc = Path("/proc") / pid
        try:
            executable = (proc / "exe").resolve(strict=True).name
            if not re.fullmatch(r"gzserver(?:-\d+(?:\.\d+)*)?", executable):
                continue
            args = (proc / "cmdline").read_bytes().decode().strip("\0").split("\0")
            log = next((Path(a[7:]) for a in args if a.startswith("__log:=")), None)
            root = workspace / ".runtime_tmp"
            if log is None or root not in log.parents:
                continue
            tag = log.relative_to(root).parts[0]
            if not TAGS.fullmatch(tag):
                continue
            env = (proc / "environ").read_bytes().split(b"\0")
            master = next(v[18:].decode() for v in env if v.startswith(b"GAZEBO_MASTER_URI="))
            if master != "http://127.0.0.1:12901":
                continue
            world = Path(next(v for v in args if v.endswith(".world")))
            return int(pid), tag, world, master, log
        except (FileNotFoundError, PermissionError, StopIteration):
            continue
    return None


def observe(workspace, dest, binary, owned):
    pid, tag, world_file, master, server_log = owned
    trial = workspace / ".runtime_tmp" / tag
    comparison = json.loads((trial / "comparison.json").read_bytes())
    contents = world_file.read_bytes()
    world_sha = hashlib.sha256(contents).hexdigest()
    if comparison["world_sha256"] != world_sha:
        raise ValueError(f"World digest differs for {tag}")
    world = ET.fromstring(contents).find("world").attrib["name"]
    folder = dest / tag
    folder.mkdir(exist_ok=True)
    index = 1
    while (folder / f"attempt_{index}").exists():
        index += 1
    output = folder / f"attempt_{index}"
    output.mkdir()
    info = dict(tag=tag, observed_gzserver_pid=pid, server_log=str(server_log),
                world=world, world_sha256=world_sha, world_file=str(world_file), master=master,
                contacts_topic=f"/gazebo/{world}/physics/contacts",
                statistics_topic=f"/gazebo/{world}/world_stats",
                message_type="gazebo.msgs.Contacts", raw_encoding="uint32 little endian length + protobuf",
                source_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                start_wall_ns=time.time_ns())
    meta = output / "source.json"
    meta.write_text(json.dumps(info, indent=2) + "\n")
    env = dict(os.environ, GAZEBO_MASTER_URI=master, GAZEBO_IP="127.0.0.1")
    print("SUBSCRIBE", tag, pid, world, flush=True)
    with (output / "subscriber.log").open("w") as log:
        child = subprocess.Popen([str(binary), world, str(output)], stdout=log, stderr=log, env=env)
        attempt_start = time.monotonic()
        try:
            while child.poll() is None:
                time.sleep(0.4)
                proc = Path("/proc") / str(pid)
                if not (proc / "exe").exists():
                    break
                if awaiting_first_packet(output, time.monotonic() - attempt_start):
                    info["reconnect_reason"] = "no_native_contact_packets_after_subscription"
                    break
        finally:
            if child.poll() is None:
                child.terminate()
            try:
                child.wait(3)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
    info.update(end_wall_ns=time.time_ns(), subscriber_returncode=child.returncode)
    meta.write_text(json.dumps(info, indent=2) + "\n")
    print("CLOSED", tag, child.returncode, flush=True)


if __name__ == "__main__":
    import resource

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--binary", type=Path, required=True)
    parser.add_argument("--idle-seconds", type=int, default=300)
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    args.output.mkdir(parents=True, exist_ok=True)
    last = time.monotonic()
    while time.monotonic() - last < args.idle_seconds:
        actual = owner(args.workspace.resolve())
        if actual:
            observe(args.workspace.resolve(), args.output.resolve(), args.binary.resolve(), actual)
            last = time.monotonic()
        time.sleep(0.7)
