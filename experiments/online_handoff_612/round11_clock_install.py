"""Apply only the clock changes to a private deployment, before installing C1.

The experiment compares four historically distinct sources. Never upgrade the
planner in one contrast to make its time policy match another's implementation.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

from round11_clock_consumers import CLOCK_HEADER, TRANSFORMS

CHECKOUT = Path(__file__).resolve().parents[2]
PORT = Path(__file__).with_name("round11_clock_port")
PATCHED = "014cd71"
ORIGINAL = "b52b998"
LEASE_REVISION = "f7c409c"
SIGNING_REVISION = "9f2ca19"
LEASE_FILES = tuple("src/egocentric_arm_planner/scripts/" + name for name in
                    ("candidate_admission.py", "optimized_trajectory_continuity_node.py"))
HELPERS = (
    "src/egocentric_arm_planner/include/egocentric_arm_planner/task_deadlines.hpp",
    "src/egocentric_arm_planner/scripts/task_deadlines.py",
    "src/care_visibility_cdf/scripts/task_deadlines.py",
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=CHECKOUT)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_bound_lease(rel, data):
    """Apply the same issuer-side simulation deadline to each retained admission variant."""
    delta = git("diff", "-U1", LEASE_REVISION+"^", LEASE_REVISION, "--", rel)
    with tempfile.TemporaryDirectory() as temp:
        src=Path(temp)/"old"
        src.write_bytes(data)
        result=subprocess.run(["patch", "-f", "-s", "--fuzz=0", "--reject-file", temp+"/reject",
                               "-o","-",str(src)],input=delta,stdout=subprocess.PIPE,check=True).stdout
    return signing_lease(rel,result)


def signing_lease(rel,data):
    if not rel.endswith("optimized_trajectory_continuity_node.py"):
        return data
    anchor=b"                                self._verification_safe_count += 1\n"
    following=b"                            if committed is not None:\n"
    change_from=anchor+following
    source=git("show",SIGNING_REVISION+":"+rel)
    begin=source.index(b"                                deadline_ns = (self._admission_entries.get(")
    end=source.index(following,begin)
    if data.count(change_from)!=1:
        raise ValueError("Unexpected native signing branch in frozen receiver")
    return data.replace(change_from,source[begin:end]+following)


def install(tree):
    tree = Path(tree).resolve()
    if tree == CHECKOUT or (tree / ".git").exists():
        raise ValueError("Use a private runtime tree")
    ports = json.loads((PORT / "versions.json").read_text())
    sources = git("diff", "--name-only", PATCHED + "^", PATCHED, "--", "src").decode().splitlines()
    changes, receipts = {}, {}
    for rel in sources:
        if rel.endswith("CMakeLists.txt"):
            continue  # ROS loads these modules from each package's script directory.
        target = tree / rel
        if target.is_symlink() and target.is_dir():
            raise ValueError("Unexpected linked directory " + rel)
        if rel in HELPERS:
            source = HELPERS[1] if rel == HELPERS[2] else rel
            result = git("show", PATCHED + ":" + source)
            original = None
        elif not target.is_file():
            continue  # The frozen version predates this optional feature.
        else:
            original = target.read_bytes()
            if original == git("show", ORIGINAL + ":" + rel):
                result = git("show", PATCHED + ":" + rel)
            else:
                port = ports.get(digest(original))
                if port is None or port[0] != rel:
                    raise ValueError("Unregistered clock input " + rel + " " + digest(original))
                result = subprocess.run(["patch", "-s", "--fuzz=0", "-o", "-", str(target), str(PORT / port[1])],
                                        check=True, stdout=subprocess.PIPE).stdout
                if digest(result) != port[2]:
                    raise ValueError("Clock patch digest mismatch in " + rel)
        changes[target] = result
        receipts[rel] = dict(before=digest(original) if original is not None else None, after=digest(result))
    header = (CHECKOUT / CLOCK_HEADER).read_bytes()
    changes[tree / CLOCK_HEADER] = header
    receipts[CLOCK_HEADER] = dict(before=None, after=digest(header))
    consumers = json.loads((PORT / "consumers.json").read_text())
    for rel, transform in TRANSFORMS.items():
        target = tree / rel
        if not target.is_file():
            continue
        original = target.read_bytes()
        registered = consumers[rel].get(digest(original))
        if registered is None:
            raise ValueError("Unregistered robot clock consumer " + rel)
        result = transform(original.decode()).encode()
        if digest(result) != registered:
            raise ValueError("Clock consumer hash mismatch in " + rel)
        if original != result:
            changes[target] = result
        receipts[rel] = dict(before=digest(original), after=digest(result))
    lease_sources=json.loads((PORT / "transport.json").read_bytes())
    for rel in LEASE_FILES:
        target=tree/rel
        data=changes[target] if target in changes else target.read_bytes()
        fixed=source_bound_lease(rel,data)
        if lease_sources[rel].get(digest(data))!=digest(fixed):
            raise ValueError("Unregistered admission transport source in "+rel)
        changes[target]=fixed
        record=receipts.setdefault(rel,dict(before=digest(data)))
        record.update(after=digest(fixed),transport_before=digest(data),transport_revision=LEASE_REVISION)
        if rel.endswith("optimized_trajectory_continuity_node.py"):
            record["signing_revision"]=SIGNING_REVISION
    for target, data in changes.items():
        target.parent.mkdir(exist_ok=True, parents=True)
        # Frozen runtimes may contain symlinks or hardlinks to the release.
        temp = target.with_name(target.name + ".round11-clock")
        temp.write_bytes(data)
        temp.chmod(target.stat().st_mode & 0o777 if target.exists() else 0o644)
        os.replace(temp, target)
    return receipts


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tree", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(install(args.tree), indent=2, sort_keys=True)
    if args.output:
        args.output.write_text(report + "\n")
    else:
        print(report)
