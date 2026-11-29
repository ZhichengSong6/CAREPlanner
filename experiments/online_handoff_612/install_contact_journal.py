"""Install a passive native Gazebo system plugin in a private benchmark runtime."""
import hashlib
import json
from pathlib import Path
import shutil
import time
import xml.etree.ElementTree as ET


def install(runtime, binary, directory, world, tag):
    binary = Path(binary).resolve(strict=True)
    if any(c.isspace() for c in str(binary)):
        raise ValueError("Gazebo's system plugin path must be a single argument")
    local = Path("src/arm_description/launch/gazebo_maixsense_world.launch")
    launch = runtime / local
    # The same seeded world is used for both configurations. Only the server
    # command in the private deployment gets the observation plugin.
    content = launch.read_text()
    anchor = 'name="extra_gazebo_args" value="--seed $(optenv CARE_SIM_SEED 0)"'
    if content.count(anchor) != 1:
        raise ValueError("Cannot identify the seeded Gazebo command")
    temp = launch.with_suffix(".journal")
    temp.write_text(content.replace(anchor, anchor[:-1] + " -s " + str(binary) + '"'))
    shutil.copymode(launch, temp)
    temp.replace(launch)
    directory.mkdir(parents=True, exist_ok=False)
    metadata = directory / "source.json"
    info = dict(tag=tag, world=ET.parse(world).find("world").get("name"),
                world_file=str(world), world_sha256=hashlib.sha256(world.read_bytes()).hexdigest(),
                source_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                physics_source="gazebo::physics::ContactManager at WorldUpdateEnd",
                raw_encoding="uint32 little endian length + gazebo.msgs.Contacts",
                start_wall_ns=time.time_ns())
    metadata.write_text(json.dumps(info, indent=2) + "\n")
    return local, metadata


def close(metadata):
    info = json.loads(metadata.read_bytes())
    info["end_wall_ns"] = time.time_ns()
    metadata.write_text(json.dumps(info, indent=2) + "\n")
