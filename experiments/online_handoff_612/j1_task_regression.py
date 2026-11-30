"""Run the pre-registered 12 case014 windows under the independently validated model."""

import argparse
from copy import deepcopy
from pathlib import Path

from run_round8_regression import STUDY, digest, immutable, load, run_pair
from run_round9_regression import approved_table, freeze, verify_deployed


def scenarios():
    return [
        (g, s, r)
        for r in (1, 2, 3)
        for s in ("clutter", "empty")
        for g in ("baseline", "g2")
    ]


def enrolled(workspace):
    study = workspace / STUDY
    old = study / "612_round9/i3a"
    out = study / "612_round10/j1/i3a"
    accepted = out.parent / "v1_gate.json"
    model = approved_table(workspace, accepted)
    verified = load(accepted)
    independent = out.parent / verified["cohort"] / "assessment.json"
    if (
        verified["verified_independent"] < 200
        or digest(independent) != verified["assessment_sha256"]
        or load(independent)["qualified"] is not True
    ):
        raise ValueError("J1 requires a prospective physical qualification")
    configuration = deepcopy(freeze(workspace))
    configuration.update(
        approved_unified_file=str(model),
        approved_unified_sha256=digest(model),
        I1_gate_sha256=digest(accepted),
        round9_original_config_sha256=digest(old / "deployment.json"),
    )
    immutable(out / "deployment.json", configuration)
    immutable(out / "runner.json", load(old / "runner.json"))
    immutable(
        out / "preregistration.json",
        dict(
            seed=2026112620,
            case="014",
            wall_s=60,
            scenes=["height_clutter", "empty"],
            groups=["F1+F2", "F1+G2+H1+speed cap"],
            ordered=[dict(group=g, scene=s, repeat=r) for g, s, r in scenarios()],
            holdout_gate_sha256=digest(accepted),
            approved_model_sha256=digest(model),
            frozen_config_sha256=digest(out / "deployment.json"),
            frozen_source_sha256=digest(out / "runner.json"),
            safety={
                "world_contact_all_ticks": True,
                "baseline_table": "unchanged F2",
                "unified_floor_m": 0.005,
            },
            complete_window="A clean pre-goal controller receipt and full physics contact sequence are required. Armed underperformance or recorded contact remains a measured outcome.",
        ),
    )
    return out, configuration, model


def run(workspace, selection, max_retries=2):
    out, config, model = enrolled(workspace)
    for group, scene, repeat in selection:
        for _ in range(max_retries + 1):
            entry = run_pair(
                workspace,
                group,
                scene,
                repeat,
                output=out,
                tag_prefix="c620a",
                unified_file=model,
            )
            if entry["valid"]:
                verify_deployed(workspace, out, entry, config)
                break
        else:
            raise RuntimeError(
                "Review the fresh recording failures for " + str((group, scene, repeat))
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("register", "collect", "score"))
    p.add_argument("--workspace", type=Path, required=True)
    p.add_argument("--repeat", type=int, choices=(1, 2, 3))
    p.add_argument("--scene", choices=("empty", "clutter"))
    p.add_argument("--group", choices=("baseline", "g2"))
    a = p.parse_args()
    root = a.workspace.resolve()
    if a.action == "register":
        print(enrolled(root)[0])
    elif a.action == "collect":
        run(
            root,
            [
                x
                for x in scenarios()
                if all(
                    val is None or val == item
                    for val, item in zip((a.group, a.scene, a.repeat), x)
                )
            ],
        )
    else:
        import sys

        sys.path.insert(
            0,
            str(
                root
                / "experiments/unknown_task_lookahead_20261117/revisions/terminal_brake_followup"
            ),
        )
        from score_round9_regression import report

        out, _, _ = enrolled(root)
        report(root, out, approved=out.parent / "v1_gate.json")
