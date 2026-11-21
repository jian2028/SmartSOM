"""Lookahead Rule: the combined Rule that does not load a job with nowhere to go."""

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
