"""Bind the Round 12 ray treatment to the exact Round 11 C5r simulation stack."""

import ast
import json
from pathlib import Path
import shutil

import yaml

from round11_runtime import put
from run_round8_regression import STUDY, digest, immutable, load, save


PIPELINE = "G2_H1_cap_Cr_noreturn"
MAP_PACKAGE = "src/care_confidence_map"
FILES = (
    "scripts/ray_evidence.py",
    "scripts/ray_prediction.py",
    "scripts/valid_ray_node.py",
    "src/care_visibility_cdf/scripts/viewpoint_search.py",
    "src/care_visibility_cdf/scripts/viewpoint_goal.py",
    "src/care_visibility_cdf/scripts/local_chain_rays.py",
    MAP_PACKAGE + "/launch/tof_fusion_self_filter.launch",
    MAP_PACKAGE + "/include/care_confidence_map/gazebo_ray_intrinsics.hpp",
    MAP_PACKAGE + "/include/care_confidence_map/ray_free_provenance.hpp",
    MAP_PACKAGE + "/src/tof_fusion_self_filter_node.cpp",
    MAP_PACKAGE + "/src/confidence_map_node.cpp",
)


def verify_a(root):
    d = root / STUDY / "612_round12/a"
    adapter = load(d/"disabled_adapter_replay.json")
    native = load(d/"native_map_replay_retry/byte_replay.json")
    optics = load(d/"preflight_clutter/optics_receipt.json")
    matched = len(optics["heads"])==8 and all(0.<=h["max_error_deg"]<=.01 and h["finite"]>0
                                             for h in optics["heads"].values())
    if (not load(d/"geometry.json")["passed"] or not matched or not native["count"]
            or not all(r["same"] for r in native["results"]) or not adapter["matched"]
            or adapter["identical"]!=adapter["recorded"] or adapter["unmatched"]):
        raise ValueError("Round 12 optics, configuration, or disabled native replay failed")


def check_finite_routes(runtime):
    """Require the deployed measured-route selectors to conjoin their hit gate."""
    expected = ast.dump(ast.parse("rays['hit'] != 0", mode="eval").body)

    def requires_hit(value):
        if isinstance(value, ast.BinOp) and isinstance(value.op, ast.BitAnd):
            return requires_hit(value.left) or requires_hit(value.right)
        return ast.dump(value) == expected

    scripts = runtime / "src/care_visibility_cdf/scripts"
    receipt = {}
    for name in ("live_tof_route.py", "measured_task_route.py"):
        file = scripts / name
        parsed = ast.parse(file.read_text(), filename=str(file))
        masks = [node.value for node in ast.walk(parsed) if isinstance(node, ast.Assign)
                 and any(isinstance(target, ast.Name) and target.id == "valid"
                         for target in node.targets)]
        if len(masks) != 1 or not requires_hit(masks[0]):
            raise ValueError("The deployed observation route does not require a real ray hit: " + name)
        receipt[name] = digest(file)
    return receipt


def install_diagnostic_prior(workspace, runtime):
    frozen = workspace / ".runtime_tmp/c621_sources/phase_e/src/care_confidence_map/config/confidence_map_static_box_ray.yaml"
    modern = workspace / STUDY.parent / "graduated_initial_prior_100mm_map.yaml"
    if not modern.is_file():
        modern = workspace / "outputs/r1_unknown_task_lookahead_20261117/graduated_initial_prior_100mm_map.yaml"
    key = "link_inflation_radius"
    settings = yaml.safe_load(modern.read_text())
    radii = yaml.safe_load(frozen.read_text())["current_body_prior"][key]
    settings["current_body_prior"][key] = radii
    relative = "src/care_confidence_map/config/round12_diagnostic_prior.yaml"
    put(runtime, relative, yaml.safe_dump(settings).encode(), 0o644)
    # The 611 launcher explicitly sets its map YAML. Change its one private
    # path for this registered diagnostic group, retaining the post-arm gate.
    entry = "scripts/online_planner_611.bash"
    if not (runtime / entry).exists():
        # The registered native harness injects child environment controls
        # directly and carries no sourced 611 shell entry.
        return dict(CONFIDENCE_MAP_CONFIG_FILE=str(runtime / relative),
                    CARE_INITIAL_LINK_CLEARANCE_M=json.dumps(radii))
    src = (runtime / entry).read_text()
    marker = "src/care_confidence_map/config/graduated_initial_prior_100mm_map.yaml"
    if src.count(marker) != 1:
        raise ValueError("Missing private 611 prior selection")
    put(runtime, entry, src.replace(marker,relative).encode(), (runtime/entry).stat().st_mode)
    clearance = "export CARE_INITIAL_LINK_CLEARANCE_M="
    lines = (runtime/entry).read_text().splitlines(keepends=True)
    if sum(line.startswith(clearance) for line in lines)!=1:
        raise ValueError("Missing 611 startup geometry check")
    text = "".join(clearance + "'" + json.dumps(radii) + "'\n" if line.startswith(clearance) else line
                   for line in lines)
    put(runtime,entry,text.encode(),(runtime/entry).stat().st_mode)
    return dict(CONFIDENCE_MAP_CONFIG_FILE=str(runtime / relative),
                CARE_INITIAL_LINK_CLEARANCE_M=json.dumps(radii))


def prepare(root, checkout):
    from run_round11_c5r import validate_release

    validate_release(root)
    verify_a(root)
    study = root / STUDY
    old = load(study/"612_round11/c5r/native.json")
    old_tree = Path(old["source_tree"])
    folder = root/".runtime_tmp/c622_build"/PIPELINE
    tree = folder/"tree"
    output = study/"612_round12/c/native.json"
    binroot = root/".runtime_tmp/c622_no_return/v2/native"
    if output.is_file():
        existing = load(output)
        if any(digest(tree/f)!=existing["changed_sources"][f] for f in FILES):
            raise ValueError("Private Round 12 perception snapshot differs")
        return existing
    folder.mkdir(parents=True,exist_ok=True)
    if not tree.is_dir():
        shutil.copytree(old_tree,tree,symlinks=True)
    if not (folder/"safety").exists():
        (folder/"safety").symlink_to(old_tree.parent/"safety",target_is_directory=True)
    if not (folder/"native").exists():
        (folder/"native").symlink_to(old_tree.parent/"native",target_is_directory=True)
    sources = {}
    for name in FILES:
        dest = tree/name
        if dest.is_symlink():
            dest.unlink()
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(checkout/name,dest)
        sources[name] = digest(dest)
    binaries = dict(old["binaries"])
    for executable in ("confidence_map_node","tof_fusion_self_filter_node"):
        artifact = binroot/executable
        compilation = load(binroot/(executable+".json"))
        if (digest(artifact)!=compilation["sha256"]
                or any(sources.get(file)!=sha for file,sha in compilation["sources"].items())):
            raise ValueError("Round 12 perception binary does not match its sources")
        binaries["devel/lib/care_confidence_map/"+executable] = dict(file=str(artifact),sha256=digest(artifact))
    entry = dict(old, pipeline=PIPELINE,source_tree=str(tree),binaries=binaries, tracking_base_tree=str(old_tree),
                 changed_sources={**old["changed_sources"],**sources},round12_perception_sources=sorted(sources))
    original_snapshot = load(old_tree/"round3_sources.json")
    save(tree/"round3_sources.json", dict(original_snapshot,
         files={**original_snapshot["files"],**sources},
         additional_files=sorted(set(original_snapshot["additional_files"])|set(FILES))))
    immutable(output,entry)
    return entry
