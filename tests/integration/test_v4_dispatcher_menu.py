"""LOOKAHEAD menu rule: equal to the lookahead Rule's dispatcher, usable by DDQN."""

from pathlib import Path

import torch
import yaml

from smartsom.algorithms.base_policy import build_policy
from smartsom.config.base_diagnostic import BaseAlgorithm, load_inputs
from smartsom.experiments.reservation_runtime import episode
from smartsom.representations.v2.observation import FEATURES

ROOT = Path(__file__).resolve().parents[2]
DISPATCHER = ("dispatcher.pickup", "dispatcher.delivery")


def on_rule(options, points):
    """The same algorithm with ``points`` decided by the lookahead Rule directly."""
    document = options.model_dump(mode="json", by_alias=True)
    actions = document["action_representation"]
    for point in points:
        document["production"]["bindings"][point] = "rule"
        actions["roles"][point.split(".")[0]] = "direct"
        del actions["rules"][point]
    used = {name for names in actions["rules"].values() for name in names}
    actions["custom_rules"] = {
        name: spec for name, spec in actions["custom_rules"].items() if name in used
    }
    return BaseAlgorithm.model_validate(document)


def algorithm(name):
    path = ROOT / f"configs/algorithms/v4/small/{name}.yaml"
    return BaseAlgorithm.model_validate(yaml.safe_load(path.read_text()))


def test_fixed_lookahead_menu_rule_reproduces_the_rules_dispatcher():
    # The world of a V3 rule experiment, the algorithms of the V4 fixed-rule check.
    _, factory, workload, _, _ = load_inputs(
        ROOT / "experiments/v3/small/rule-combined/experiment.yaml"
    )
    workload = workload.model_copy(update={"orders": 40, "initial_orders": 8})
    menu = algorithm("ceiling-cr-lookahead-lookahead")
    for point in DISPATCHER:
        assert menu.action_representation.rules[point] == ("v4_LOOKAHEAD",)
    # The machines follow the Rule in every run, so no decision is random: the
    # random policy only ever sees the single candidate a menu rule picked.
    machines = ("machine.process",)
    reports = []
    for variant in (
        on_rule(menu, machines),
        on_rule(menu, machines + DISPATCHER),
        on_rule(algorithm("ceiling-cr-npf-ndf"), machines),
    ):
        report, rewards, _ = episode(
            factory,
            workload,
            variant,
            build_policy(variant, 101, training=False),
            1,
            "normal",
            3000,
            episode_end="drain_deadline",
            metrics_level="off",
        )
        assert report["status"] == "completed" and report["completed"] == 40
        # Not the outcome: the clock, and the audit of which menus were in use.
        del report["wall_seconds"], report["rule_actions"]
        reports.append((report, rewards))
    on_menu_rule, on_the_rule, on_nearest = reports
    assert on_menu_rule == on_the_rule
    # The world tells dispatchers apart: nearest-first ends at another tick.
    assert on_nearest[0]["tick"] != on_the_rule[0]["tick"]


def test_learner_rolls_out_updates_and_restores_with_the_menu_rule(tmp_path):
    ex, factory, workload, base, _ = load_inputs(
        ROOT / "experiments/v3/small/base-shared/experiment.yaml"
    )
    path = ROOT / "configs/algorithms/v4/small/md-rule-la-ddqn.yaml"
    document = yaml.safe_load(path.read_text())
    document["production"]["policies"]["dqn"]["learner"]["params"].update(
        batch_size=4,
        warmup_transitions=4,
        update_every=4,
        updates_per_transition=0.25,
    )
    options = BaseAlgorithm.model_validate(document)
    options._owner_ids = base._owner_ids
    policy = build_policy(options, 101)
    report, rewards, final = episode(
        factory,
        workload,
        options,
        policy,
        19,
        "normal",
        ex.drain_ticks,
        max_ticks=600,
        metrics_level="off",
    )
    assert report["decisions"] > 0
    # Each dispatcher decision offers the menu rule, coded all-zero next to the
    # one-hot codes of the catalog rules.
    seen = set()
    for record in policy.records:
        request = record["request"]
        point = f"{request.group}.{request.stage}"
        if point not in DISPATCHER:
            continue
        seen.add(point)
        # A projected identity reads rule:<group>:<stage>:<rule>:mode=<mode>.
        codes = {
            candidate.identity.split(":")[3]: row[FEATURES[point] :]
            for candidate, row in zip(
                request.candidates, request.inputs["candidates"], strict=True
            )
        }
        assert sum(codes.pop("v4_LOOKAHEAD")) == 0
        assert codes and all(sum(code) == 1 for code in codes.values())
    assert seen == set(DISPATCHER)
    policy.update(rewards, terminal=False, final_critic=final)
    assert policy.updates > 0
    saved = tmp_path / "model.pt"
    policy.save(saved)
    restored = build_policy(options, 999)
    restored.load(saved)
    assert all(
        torch.equal(value, restored.learner.models.state_dict()[key])
        for key, value in policy.learner.models.state_dict().items()
    )
