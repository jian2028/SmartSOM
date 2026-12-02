"""Lookahead Rule: the combined Rule that does not load a job with nowhere to go."""

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from smartsom.domain.base_decisions import BaseCandidate, BaseDecision
from smartsom.policies.rule_combined import BaseRule as CombinedRule
from smartsom.policies.rule_lookahead import create_policy

ROOT = Path(__file__).resolve().parents[2]


def pickup_request(rows, wait=True):
    candidates = tuple(BaseCandidate(name, (name,)) for name in rows)
    if wait:
        candidates += (BaseCandidate("wait", ("EMPTY_WAIT",)),)
    values = {
        name: {
            "distance": d,
            "ready_count": r,
            "ready_min_due": due[0] if due else 0,
            "deliverable_count": k,
        }
        for name, (d, r, k, *due) in rows.items()
    }
    return BaseDecision(
        0, "dispatcher", "agv", "pickup", candidates, inputs={"candidates": values}
    )


def test_pickup_prefers_a_source_with_a_deliverable_job_over_a_nearer_one():
    request = pickup_request({"near": (1, 2, 0), "far": (9, 1, 1)})
    assert create_policy().choose(request) == ("far",)
    assert CombinedRule().choose(request) == ("near",)


def test_pickup_keeps_the_combined_order_among_deliverable_sources():
    request = pickup_request({"a": (2, 1, 1), "b": (1, 3, 2)})
    assert create_policy().choose(request) == CombinedRule().choose(request) == ("b",)


def test_pickup_breaks_distance_ties_by_earliest_due_then_name():
    request = pickup_request({"a": (2, 1, 1, 9), "b": (2, 1, 1, 5)})
    assert create_policy().choose(request) == ("b",)
    request = pickup_request({"b": (2, 1, 1, 5), "a": (2, 1, 1, 5)})
    assert create_policy().choose(request) == ("a",)


def test_pickup_pre_positions_at_a_source_with_nothing_ready():
    request = pickup_request({"blocked": (1, 2, 0), "empty": (5, 0, 0)})
    assert create_policy().choose(request) == ("empty",)


def test_pickup_waits_when_every_ready_job_is_undeliverable():
    request = pickup_request({"a": (1, 2, 0), "b": (3, 1, 0)})
    assert create_policy().choose(request) == ("EMPTY_WAIT",)


def test_pickup_without_the_wait_action_falls_back_to_the_nearest_source():
    request = pickup_request({"a": (1, 2, 0), "b": (3, 1, 0)}, wait=False)
    assert create_policy().choose(request) == ("a",)


@pytest.mark.parametrize("group", ["post", "input"])
def test_loading_takes_a_deliverable_job_before_an_earlier_due_one(group):
    candidates = (
        BaseCandidate("load:urgent:agv", ("urgent", "agv")),
        BaseCandidate("load:later:agv", ("later", "agv")),
        BaseCandidate("load:latest:agv", ("latest", "agv")),
    )
    values = {
        "load:urgent:agv": {"due_slack": 1, "deliverable": False},
        "load:later:agv": {"due_slack": 5, "deliverable": True},
        "load:latest:agv": {"due_slack": 9, "deliverable": True},
    }
    request = BaseDecision(
        0, group, "owner", "service", candidates, inputs={"candidates": values}
    )
    assert create_policy().choose(request) == ("later", "agv")
    assert CombinedRule().choose(request) == ("urgent", "agv")


def test_loading_orders_deliverable_jobs_by_due_slack():
    candidates = (
        BaseCandidate("load:a:agv", ("a", "agv")),
        BaseCandidate("load:b:agv", ("b", "agv")),
    )
    values = {
        "load:a:agv": {"due_slack": 9, "deliverable": True},
        "load:b:agv": {"due_slack": 2, "deliverable": True},
    }
    request = BaseDecision(
        0, "post", "owner", "service", candidates, inputs={"candidates": values}
    )
    assert create_policy().choose(request) == ("b", "agv")


def test_loading_breaks_due_ties_by_name():
    candidates = (
        BaseCandidate("load:b:agv", ("b", "agv")),
        BaseCandidate("load:a:agv", ("a", "agv")),
    )
    values = {c.identity: {"due_slack": 3, "deliverable": True} for c in candidates}
    request = BaseDecision(
        0, "post", "owner", "service", candidates, inputs={"candidates": values}
    )
    assert create_policy().choose(request) == ("a", "agv")


@pytest.mark.parametrize(
    "group,stage",
    [
        ("dispatcher", "delivery"),
        ("pre", "accept"),
        ("post", "accept"),
        ("pre", "service"),
    ],
)
def test_other_decisions_are_the_combined_rule(group, stage):
    candidates = (BaseCandidate("a", ("a",)), BaseCandidate("b", ("b",)))
    if stage == "accept":
        candidates += (BaseCandidate("stop", ("STOP",)),)
    values = {
        "a": {"distance": 2, "ready_count": 1, "due_slack": 5},
        "b": {"distance": 1, "ready_count": 0, "due_slack": 1},
    }
    request = BaseDecision(
        0, group, "owner", stage, candidates, inputs={"candidates": values}
    )
    assert create_policy().choose(request) == CombinedRule().choose(request)


def test_machine_decision_is_the_combined_rule():
    jobs = {"job": {"due_ticks": 99, "normal_ticks": 10, "remaining_normal_ticks": 100}}
    candidates = tuple(
        BaseCandidate(f"job:{mode}", ("job", mode))
        for mode in ("slow", "normal", "fast")
    )
    request = BaseDecision(
        0,
        "machine",
        "machine_00",
        "process",
        candidates,
        inputs={
            "machine_jobs": jobs,
            "candidates": {c.identity: {"nominal_duration": 10} for c in candidates},
        },
    )
    assert create_policy().choose(request) == CombinedRule().choose(request)


@pytest.mark.parametrize("mode", ["slow", "normal", "fast"])
def test_a_fixed_mode_keeps_the_rules_job_and_changes_only_the_mode(mode):
    jobs = {
        "late": {"due_ticks": 5, "normal_ticks": 10, "remaining_normal_ticks": 100},
        "early": {"due_ticks": 900, "normal_ticks": 10, "remaining_normal_ticks": 10},
    }
    candidates = tuple(
        BaseCandidate(f"{job}:{m}", (job, m))
        for job in jobs
        for m in ("slow", "normal", "fast")
    )
    request = BaseDecision(
        0,
        "machine",
        "machine_00",
        "process",
        candidates,
        inputs={
            "machine_jobs": jobs,
            "candidates": {c.identity: {"nominal_duration": 10} for c in candidates},
        },
    )
    assert create_policy().choose(request) == ("late", "fast")
    assert create_policy(mode=mode).choose(request) == ("late", mode)
    # Where the fixed mode is not offered the Rule's own choice stands.
    offered = replace(
        request, candidates=tuple(c for c in candidates if c.action[1] != mode)
    )
    assert create_policy(mode=mode).choose(offered) == create_policy().choose(offered)


def mode_request(due, work, queue=1):
    jobs = {
        f"j{i}": {
            "due_ticks": due + i,
            "normal_ticks": 10,
            "remaining_normal_ticks": work,
        }
        for i in range(queue)
    }
    candidates = tuple(
        BaseCandidate(f"{job}:{m}", (job, m))
        for job in jobs
        for m in ("slow", "normal", "fast")
    )
    return BaseDecision(
        0,
        "machine",
        "machine_00",
        "process",
        candidates,
        inputs={
            "machine_jobs": jobs,
            "candidates": {c.identity: {"nominal_duration": 10} for c in candidates},
        },
    )


@pytest.mark.parametrize("due", [-5, 99, 100, 119, 120, 121, 400])
def test_the_default_mode_rule_is_the_rules_own_mode(due):
    request = mode_request(due, 100)
    assert create_policy(mode_rule={}).choose(request) == create_policy().choose(
        request
    )


def test_mode_thresholds_on_slack_queue_and_the_slow_switch():
    choose = lambda request, **rule: create_policy(mode_rule=rule).choose(request)  # noqa: E731
    # Time to due 150 on 100 of work: slow for the Rule.
    assert choose(mode_request(150, 100)) == ("j0", "slow")
    assert choose(mode_request(150, 100), fast_cr=2.0) == ("j0", "fast")
    assert choose(mode_request(150, 100), normal_cr=2.0) == ("j0", "normal")
    assert choose(mode_request(150, 100), slow=False) == ("j0", "normal")
    # The queue is the number of jobs the machine can choose from.
    assert choose(mode_request(150, 100, 3), fast_queue=3) == ("j0", "fast")
    assert choose(mode_request(150, 100, 2), fast_queue=3) == ("j0", "slow")
    assert choose(mode_request(150, 100, 2), fast_queue=3, normal_queue=2) == (
        "j0",
        "normal",
    )


def test_mode_rule_rejects_unknown_keys_and_a_fixed_mode_together():
    with pytest.raises(ValueError, match="mode_rule"):
        create_policy(mode_rule={"fast": 2})
    with pytest.raises(ValueError, match="mode_rule"):
        create_policy(mode="fast", mode_rule={})


def test_a_fixed_mode_must_be_a_known_mode():
    with pytest.raises(ValueError, match="unknown processing mode"):
        create_policy(mode="turbo")


def test_centralized_control_is_rejected():
    with pytest.raises(ValueError, match="distributed control only"):
        create_policy(control="centralized")


def facts(*, quota, vehicles=None, down=()):
    """Two machines can do B; m1 does A. Jobs: a0 needs A, b0/b1 need B, done is finished."""
    step = lambda op: SimpleNamespace(operation_type=op)  # noqa: E731
    demands = {
        "dA": SimpleNamespace(steps=(step("A"),)),
        "dB": SimpleNamespace(steps=(step("A"), step("B"))),
    }
    jobs = {
        "a0": {"demand": "dA", "step": 0},
        "b0": {"demand": "dB", "step": 1},
        "b1": {"demand": "dB", "step": 1},
        "riding": {"demand": "dB", "step": 1},
        "done": {"demand": "dA", "step": 1},
    }
    machines = {
        "m1": SimpleNamespace(operation_types=("A", "B")),
        "m2": SimpleNamespace(operation_types=("B",)),
    }
    return SimpleNamespace(
        jobs=jobs,
        demands=demands,
        machines=machines,
        pre={"m1": "m1_pre", "m2": "m2_pre"},
        machine_state={m: {"down": m in down} for m in machines},
        agvs=vehicles or {},
        quota=lambda owner: quota[owner],
        ready=lambda owner: {"post": ("b0", "b1", "done"), "input": ("a0",)}[owner],
        component_cache={},
    )


def observe(monkeypatch, world, request):
    import smartsom.observations.rule_lookahead as module

    monkeypatch.setattr(
        module,
        "create_combined_observation",
        lambda: (
            lambda facts, request: {
                "candidates": {c.identity: {} for c in request.candidates}
            }
        ),
    )
    return module.create_observation()(world, request)["candidates"]


def source_request():
    return BaseDecision(
        0,
        "dispatcher",
        "agv",
        "pickup",
        (
            BaseCandidate("post", ("post",)),
            BaseCandidate("input", ("input",)),
            BaseCandidate("wait", ("EMPTY_WAIT",)),
        ),
    )


def test_deliverable_count_uses_station_room_and_counts_finished_jobs(monkeypatch):
    world = facts(quota={"m1_pre": 0, "m2_pre": 1})
    rows = observe(monkeypatch, world, source_request())
    assert rows == {
        "post": {"deliverable_count": 3},
        "input": {"deliverable_count": 0},
        "wait": {},
    }


def test_a_load_riding_without_a_destination_uses_up_the_room(monkeypatch):
    vehicles = {
        "floating": {"job": "riding", "target": None, "service": None},
        "committed": {
            "job": "riding",
            "target": {"owner": "m2_pre"},
            "service": None,
        },
        "empty": {"job": None, "target": None, "service": None},
    }
    world = facts(quota={"m1_pre": 0, "m2_pre": 1}, vehicles=vehicles)
    rows = observe(monkeypatch, world, source_request())
    assert rows["post"] == {"deliverable_count": 1}


def test_loads_with_a_destination_do_not_use_up_the_room(monkeypatch):
    # The station quota already counts a load that is on its way or being unloaded.
    vehicles = {
        "committed": {
            "job": "riding",
            "target": {"owner": "m2_pre"},
            "service": None,
        },
        "unloading": {
            "job": "riding",
            "target": {"owner": "m2_pre"},
            "service": {"kind": "drop_off", "job": "riding"},
        },
        "empty": {"job": None, "target": {"owner": "post"}, "service": None},
    }
    world = facts(quota={"m1_pre": 0, "m2_pre": 1}, vehicles=vehicles)
    rows = observe(monkeypatch, world, source_request())
    assert rows["post"] == {"deliverable_count": 3}


def test_a_load_being_picked_up_uses_up_the_room(monkeypatch):
    vehicles = {
        "loading": {
            "job": None,
            "target": {"owner": "post"},
            "service": {"kind": "pickup", "job": "riding"},
        },
    }
    world = facts(quota={"m1_pre": 0, "m2_pre": 1}, vehicles=vehicles)
    rows = observe(monkeypatch, world, source_request())
    assert rows["post"] == {"deliverable_count": 1}
    # Counted once: a second unit of room is still free.
    world = facts(quota={"m1_pre": 0, "m2_pre": 2}, vehicles=vehicles)
    rows = observe(monkeypatch, world, source_request())
    assert rows["post"] == {"deliverable_count": 3}


def test_each_floating_load_counts_against_every_machine_that_could_take_it(
    monkeypatch,
):
    vehicles = {
        name: {"job": "riding", "target": None, "service": None}
        for name in ("first", "second")
    }
    world = facts(quota={"m1_pre": 1, "m2_pre": 2}, vehicles=vehicles)
    rows = observe(monkeypatch, world, source_request())
    assert rows["post"] == {"deliverable_count": 1}
    world = facts(quota={"m1_pre": 1, "m2_pre": 3}, vehicles=vehicles)
    rows = observe(monkeypatch, world, source_request())
    assert rows["post"] == {"deliverable_count": 3}


def test_a_machine_that_is_down_offers_no_room(monkeypatch):
    world = facts(quota={"m1_pre": 3, "m2_pre": 3}, down=("m1", "m2"))
    rows = observe(monkeypatch, world, source_request())
    assert rows["post"] == {"deliverable_count": 1}
    assert rows["input"] == {"deliverable_count": 0}


def test_loading_candidates_are_marked_per_job(monkeypatch):
    request = BaseDecision(
        0,
        "post",
        "post",
        "service",
        (
            BaseCandidate("load:b0:agv", ("b0", "agv")),
            BaseCandidate("load:done:agv", ("done", "agv")),
        ),
    )
    rows = observe(monkeypatch, facts(quota={"m1_pre": 0, "m2_pre": 0}), request)
    assert rows == {
        "load:b0:agv": {"deliverable": False},
        "load:done:agv": {"deliverable": True},
    }


@pytest.mark.parametrize("room,expected", [(1, True), (0, False)])
def test_entry_buffer_loading_candidates_are_marked(monkeypatch, room, expected):
    request = BaseDecision(
        0, "input", "input", "service", (BaseCandidate("load:a0:agv", ("a0", "agv")),)
    )
    rows = observe(monkeypatch, facts(quota={"m1_pre": room, "m2_pre": 5}), request)
    assert rows == {"load:a0:agv": {"deliverable": expected}}


def test_unloading_candidates_get_no_extra_inputs(monkeypatch):
    request = BaseDecision(
        0, "pre", "m1_pre", "service", (BaseCandidate("unload:agv", ("agv",)),)
    )
    rows = observe(monkeypatch, facts(quota={"m1_pre": 0, "m2_pre": 0}), request)
    assert rows == {"unload:agv": {}}


def test_authoring_only_changes_the_rule_components_and_allows_waiting():
    folder = ROOT / "configs/algorithms"
    old = yaml.safe_load((folder / "v3/small/rule-combined.yaml").read_text())
    new = yaml.safe_load((folder / "v4/small/rule-lookahead.yaml").read_text())
    policy = new["production"]["policies"]["rule"]
    assert policy["observation"]["target"] == (
        "smartsom.observations.rule_lookahead.create_observation"
    )
    assert policy["implementation"]["target"] == (
        "smartsom.policies.rule_lookahead.create_policy"
    )
    assert new["decision_protocol"]["dispatcher"]["pickup"]["allow_empty_wait"] is True
    old["production"] = new["production"]
    old["decision_protocol"]["dispatcher"]["pickup"]["allow_empty_wait"] = True
    assert old == new


def context_request(due, work, queue=1, *, wip=0, post=0, down=None, busy=0):
    request = mode_request(due, work, queue)
    context = {
        "fleet_busy": busy,
        "wip": wip,
        "post_backlog": post,
        "downstream": {job: down for job in request.inputs["machine_jobs"]},
    }
    return replace(request, inputs={**request.inputs, "machine_context": context})


def test_context_keys_are_off_by_default_and_ignore_the_context():
    full = {"load": 4, "capacity": 4, "starved": False}
    request = context_request(150, 100, 3, wip=99, post=9, down=full)
    assert create_policy(mode_rule={"fast_queue": 3}).choose(request) == ("j0", "fast")


def test_a_full_next_machine_or_post_backlog_caps_the_mode_at_normal():
    choose = lambda request, **rule: create_policy(mode_rule=rule).choose(request)  # noqa: E731
    near_full = {"load": 3, "capacity": 4, "starved": False}
    request = context_request(150, 100, 3, down=near_full)
    assert choose(request, fast_queue=3, downstream_full=1) == ("j0", "slow")
    assert choose(request, fast_queue=3, downstream_full=0) == ("j0", "fast")
    late = context_request(50, 100, 1, down=near_full)
    assert choose(late, downstream_full=1) == ("j0", "normal")
    assert choose(context_request(50, 100, 1, post=3), post_backlog=3) == (
        "j0",
        "normal",
    )
    assert choose(context_request(50, 100, 1, post=2), post_backlog=3) == ("j0", "fast")
    # The exit has no next machine and never caps.
    exit_job = context_request(50, 100, 1, down=None)
    assert choose(exit_job, downstream_full=1) == ("j0", "fast")


def test_a_starved_next_machine_or_high_wip_rushes_unless_capped():
    choose = lambda request, **rule: create_policy(mode_rule=rule).choose(request)  # noqa: E731
    starved = {"load": 0, "capacity": 4, "starved": True}
    assert choose(context_request(150, 100, down=starved), downstream_starved=True) == (
        "j0",
        "fast",
    )
    assert choose(context_request(150, 100, wip=20), wip_fast=20) == ("j0", "fast")
    assert choose(context_request(150, 100, wip=19), wip_fast=20) == ("j0", "slow")
    capped = context_request(150, 100, wip=20, post=5)
    assert choose(capped, wip_fast=20, post_backlog=5) == ("j0", "slow")


def anticipate_request(rows):
    request = pickup_request({k: v[:3] for k, v in rows.items()})
    values = request.inputs["candidates"]
    for name, (_, _, _, ready_in) in rows.items():
        values[name].update(ready_in=ready_in, travel=values[name]["distance"])
    return request


def test_anticipate_picks_the_source_that_finishes_soonest_after_arrival():
    # near finishes 20 ticks after arrival; far is done by the time we get there.
    request = anticipate_request(
        {"near": (2, 0, 0, 22), "far": (6, 0, 0, 5), "idle": (1, 0, 0, None)}
    )
    assert create_policy().choose(request) == ("idle",)
    assert create_policy(anticipate=True).choose(request) == ("far",)
    # A deliverable source still comes first.
    request = anticipate_request({"ok": (9, 1, 1, None), "soon": (1, 0, 0, 0)})
    assert create_policy(anticipate=True).choose(request) == ("ok",)
    with pytest.raises(ValueError, match="anticipate"):
        create_policy(anticipate="true")


def test_a_busy_fleet_turns_off_the_fast_triggers():
    choose = lambda request, **rule: create_policy(mode_rule=rule).choose(request)  # noqa: E731
    assert choose(context_request(150, 100, 3, busy=5), fast_queue=3, fleet_busy=5) == (
        "j0",
        "slow",
    )
    assert choose(context_request(150, 100, 3, busy=4), fast_queue=3, fleet_busy=5) == (
        "j0",
        "fast",
    )
    late = context_request(50, 100, 1, busy=6, wip=40)
    assert choose(late, fleet_busy=5, wip_fast=20) == ("j0", "normal")


def position_request(done, queue=1, due=150, work=100):
    request = mode_request(due, work, queue)
    for row in request.inputs["machine_jobs"].values():
        row["done_steps"] = done
    return request


def test_fast_until_rushes_early_operations_only():
    choose = lambda request, **rule: create_policy(mode_rule=rule).choose(request)  # noqa: E731
    assert choose(position_request(1), fast_until=2) == ("j0", "fast")
    assert choose(position_request(2), fast_until=2) == ("j0", "slow")
    assert choose(position_request(2), fast_until=2, normal_queue=1) == ("j0", "normal")


def test_no_fast_from_turns_off_every_fast_trigger_late():
    choose = lambda request, **rule: create_policy(mode_rule=rule).choose(request)  # noqa: E731
    rule = {"fast_queue": 2, "normal_queue": 1, "no_fast_from": 2}
    assert choose(position_request(1, 2), **rule) == ("j0", "fast")
    assert choose(position_request(2, 2), **rule) == ("j0", "normal")
    late = position_request(3, 1, due=50)
    assert choose(late, no_fast_from=3) == ("j0", "normal")
    assert choose(position_request(0), fast_until=1, no_fast_from=0) == ("j0", "slow")


def test_slow_from_overrides_the_queue_triggers_within_slow_max_queue():
    choose = lambda request, **rule: create_policy(mode_rule=rule).choose(request)  # noqa: E731
    base = {"fast_queue": 2, "normal_queue": 1}
    assert choose(position_request(3, 3, due=10), **base, slow_from=3) == ("j0", "slow")
    assert choose(position_request(2, 3), **base, slow_from=3) == ("j0", "fast")
    # slow_max_queue counts the other jobs waiting at the machine.
    assert choose(position_request(3, 1), **base, slow_from=3, slow_max_queue=0) == (
        "j0",
        "slow",
    )
    assert choose(position_request(3, 2), **base, slow_from=3, slow_max_queue=0) == (
        "j0",
        "fast",
    )
    assert choose(position_request(3, 2), **base, slow_from=3, slow_max_queue=1) == (
        "j0",
        "slow",
    )


def test_position_keys_are_off_by_default():
    request = position_request(4, 2)
    rule = {"fast_queue": 2, "normal_queue": 1}
    assert create_policy(mode_rule=rule).choose(request) == ("j0", "fast")


def test_nearest_pickup_option_is_the_combined_pickup_and_loading():
    request = pickup_request({"near": (1, 2, 0), "far": (9, 1, 1)})
    assert create_policy(pickup="nearest").choose(request) == ("near",)
    candidates = (
        BaseCandidate("load:urgent:agv", ("urgent", "agv")),
        BaseCandidate("load:later:agv", ("later", "agv")),
    )
    values = {
        "load:urgent:agv": {"due_slack": 1, "deliverable": False},
        "load:later:agv": {"due_slack": 5, "deliverable": True},
    }
    load = BaseDecision(
        0, "post", "post", "service", candidates, inputs={"candidates": values}
    )
    assert create_policy(pickup="nearest").choose(load) == ("urgent", "agv")
    assert create_policy().choose(load) == ("later", "agv")


def delivery_request(rows):
    candidates = tuple(BaseCandidate(name, (name,)) for name in rows)
    values = {
        name: {"distance": d, "ready_count": r, "destination_load": load}
        for name, (d, r, load) in rows.items()
    }
    return BaseDecision(
        0, "dispatcher", "agv", "delivery", candidates, inputs={"candidates": values}
    )


def test_delivery_options_pick_the_nearest_or_the_least_loaded_destination():
    request = delivery_request({"near": (1, 0.2, 3), "far": (2, 0.0, 1)})
    assert create_policy(delivery="nearest").choose(request) == ("near",)
    assert create_policy(delivery="least_loaded").choose(request) == ("far",)
    assert create_policy().choose(request) == CombinedRule().choose(request)
    tie = delivery_request({"b": (2, 0, 1), "a": (1, 0, 1)})
    assert create_policy(delivery="least_loaded").choose(tie) == ("a",)


def sequence_request(downstream, terminal=()):
    jobs = {
        j: {"due_ticks": due, "normal_ticks": 10, "remaining_normal_ticks": 10}
        for j, due in zip(downstream, (1, 2, 3, 4))
    }
    candidates = tuple(
        BaseCandidate(f"{j}:{m}", (j, m)) for j in jobs for m in ("normal", "fast")
    )
    return BaseDecision(
        0,
        "machine",
        "m",
        "process",
        candidates,
        inputs={
            "machine_jobs": jobs,
            "machine_context": {
                "downstream": downstream,
                "terminal": {j: j in terminal for j in jobs},
            },
            "candidates": {c.identity: {"nominal_duration": 1} for c in candidates},
        },
    )


def test_downstream_sequencing_prefers_room_then_starved_then_load_then_due():
    full = {"load": 4, "capacity": 4, "starved": False}
    busy = {"load": 2, "capacity": 4, "starved": False}
    idle = {"load": 0, "capacity": 4, "starved": True}
    policy = create_policy(sequence="downstream", mode="normal")
    request = sequence_request({"edd": full, "b": busy, "c": idle})
    assert policy.choose(request) == ("c", "normal")
    assert create_policy(mode="normal").choose(request) == ("edd", "normal")
    request = sequence_request({"edd": full, "b": busy, "down": None})
    assert policy.choose(request) == ("b", "normal")
    request = sequence_request({"edd": full, "last": None}, terminal=("last",))
    assert policy.choose(request) == ("last", "normal")
    unmoded = create_policy(sequence="downstream")
    assert unmoded.choose(sequence_request({"a": busy, "b": idle})) == ("b", "normal")


def test_information_value_options_reject_unknown_values():
    for key in ("pickup", "delivery", "sequence"):
        with pytest.raises(ValueError):
            create_policy(**{key: "other"})


def test_delivery_destination_load_counts_pre_inbound_and_a_busy_machine(
    monkeypatch,
):
    world = SimpleNamespace(
        station={"m1_pre": "m1", "m2_pre": "m2"},
        inventory=lambda owner: {"m1_pre": ("x",), "m2_pre": ()}[owner],
        commitments=lambda owner: {"m1_pre": ("v",), "m2_pre": ()}[owner],
        machine_state={"m1": {"status": "IDLE"}, "m2": {"status": "PROCESSING"}},
    )
    request = BaseDecision(
        0,
        "dispatcher",
        "agv",
        "delivery",
        tuple(BaseCandidate(o, (o,)) for o in ("m1_pre", "m2_pre", "output")),
    )
    import smartsom.observations.rule_lookahead as module

    monkeypatch.setattr(
        module,
        "create_combined_observation",
        lambda: (
            lambda facts, request: {
                "candidates": {c.identity: {} for c in request.candidates}
            }
        ),
    )
    rows = module.create_observation(context=True)(world, request)["candidates"]
    assert {k: v["destination_load"] for k, v in rows.items()} == {
        "m1_pre": 2,
        "m2_pre": 1,
        "output": 0,
    }
    assert module.create_observation()(world, request)["candidates"]["m1_pre"] == {}
