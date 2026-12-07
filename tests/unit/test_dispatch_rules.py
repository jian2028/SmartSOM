"""Strengthened Dispatcher rules and the Stage 3 sequencing menu of the lookahead Rule."""

from types import SimpleNamespace

import pytest

import smartsom.representations.v4.dispatch as dispatch
from smartsom.domain.base_decisions import BaseCandidate, BaseDecision
from smartsom.policies.rule_lookahead import create_policy


class Shop:
    """Sources ``{owner: {...}}`` seen from vehicle ``agv``, without a simulator.

    A job ``owner/n`` has ``due[n]``, ``work[n]`` and ``wait[n]``; ``coming`` lists
    the vehicles heading for the owner (``serving`` ones are already loading
    there, so their job is no longer in ``due``); ``space`` is
    the free output room; ``feed`` the DEMD load per job; ``closed`` the indices
    of undeliverable jobs.
    """

    def __init__(self, sources, *, released=0, completed=0, machines=4, serving=()):
        self.sources = sources
        self.roles = {
            o: "system_input" if r.get("entry") else "machine_post"
            for o, r in sources.items()
        }
        vehicles = {v for r in sources.values() for v in r.get("coming", ())}
        self.agvs = {"agv": {"cell": (0, 0), "job": None, "service": None}} | {
            v: {
                "cell": (1, 1),
                "job": None,
                "service": {"kind": "pickup", "job": "bound"} if v in serving else None,
            }
            for v in vehicles
        }
        self.routes = SimpleNamespace(to_owner=lambda cell, o: sources[o]["distance"])
        self.demands = range(released)
        self.completed = range(completed)
        self.machines = range(machines)
        self.capacity = {
            o: {"slot": r.get("space", 0) + len(r.get("due", ()))}
            for o, r in sources.items()
        }

    def ready(self, owner):
        return tuple(
            f"{owner}/{i}" for i in range(len(self.sources[owner].get("due", ())))
        )

    def inventory(self, owner):
        return self.ready(owner)

    def commitments(self, owner):
        return tuple(self.sources[owner].get("coming", ()))

    def job(self, job):
        owner, i = job.split("/")
        row = self.sources[owner]
        return (
            row["due"][int(i)],
            row.get("work", [0] * 9)[int(i)],
            row.get("wait", [0] * 9)[int(i)],
        )


def pick(monkeypatch, shop, **params):
    monkeypatch.setattr(dispatch, "view", lambda facts: shop)
    monkeypatch.setattr(
        dispatch,
        "deliverable",
        lambda facts, job: (
            int(job.split("/")[1])
            not in shop.sources[job.split("/")[0]].get("closed", ())
        ),
    )
    monkeypatch.setattr(
        dispatch,
        "_feed",
        lambda facts, job: shop.sources[job.split("/")[0]]["feed"][
            int(job.split("/")[1])
        ],
    )
    candidates = tuple(BaseCandidate(f"id:{o}", (o,)) for o in shop.sources)
    decision = BaseDecision(0, "dispatcher", "agv", "pickup", candidates)
    return dispatch.create_pickup(**params)(shop, decision, candidates)


SOURCES = {
    "near": {"distance": 1, "due": [90], "wait": [5], "space": 3, "feed": [2]},
    "old": {"distance": 4, "due": [80], "wait": [60], "space": 2, "feed": [3]},
    "many": {"distance": 6, "due": [70, 95, 99], "space": 1, "feed": [4, 4, 4]},
    "urgent": {"distance": 8, "due": [10], "work": [40], "space": 0, "feed": [5]},
    "hungry": {"distance": 9, "due": [50], "space": 2, "feed": [0]},
}


@pytest.mark.parametrize(
    ("rule", "expected"),
    [
        ("NEAREST", "near"),
        ("LWT", "old"),
        ("MOQS", "many"),
        ("MROQS", "urgent"),
        ("EDD", "urgent"),
        ("SLACK", "urgent"),
        ("DEMD", "hungry"),
    ],
)
def test_each_pickup_rule_ranks_the_sources_by_its_own_attribute(
    monkeypatch, rule, expected
):
    assert pick(monkeypatch, Shop(SOURCES), rule=rule) == f"id:{expected}"


def test_multi_attribute_presets_trade_distance_against_urgency(monkeypatch):
    sources = {
        "near": {"distance": 0, "due": [500], "space": 1},
        "late": {"distance": 10, "due": [0], "space": 1},
    }
    assert (
        pick(monkeypatch, Shop(sources), rule="MULTI", weights="distance") == "id:near"
    )
    assert pick(monkeypatch, Shop(sources), rule="MULTI", weights="due") == "id:late"
    with pytest.raises(ValueError):
        dispatch.create_pickup(rule="MULTI", weights="other")


def test_reservations_hide_ready_jobs_other_empty_vehicles_already_claim(monkeypatch):
    sources = {
        "near": {"distance": 1, "due": [5], "coming": ["v1"]},
        "far": {"distance": 7, "due": [9]},
    }
    assert pick(monkeypatch, Shop(sources)) == "id:near"
    assert pick(monkeypatch, Shop(sources), reserved=True) == "id:far"
    # A second ready job survives one claim.
    sources["near"]["due"] = [5, 6]
    assert pick(monkeypatch, Shop(sources), reserved=True) == "id:near"


def test_a_vehicle_already_loading_claims_nothing_more(monkeypatch):
    # v1 is in its pickup service at "near": its job has left ``ready``, so the
    # one remaining ready load there must stay available.
    sources = {
        "near": {"distance": 1, "due": [5], "coming": ["v1"]},
        "far": {"distance": 7, "due": [9]},
    }
    shop = Shop(sources, serving=("v1",))
    assert pick(monkeypatch, shop, reserved=True) == "id:near"
    entry = {
        "post": {"distance": 1, "due": [5]},
        "entry": {"distance": 9, "due": [50], "entry": True, "coming": ["v1"]},
    }
    # 7 in the shop, cap 8: the loading vehicle does not close the entrance.
    shop = Shop(entry, released=8, completed=0, machines=4, serving=("v1",))
    assert pick(monkeypatch, shop, release_wip=2) == "id:entry"


def test_all_switches_off_nearest_is_nr1(monkeypatch):
    from smartsom.representations.v4.rules import create_nearest

    cases = [
        # ties on distance go to the smaller identity
        {"b": {"distance": 2, "due": [1]}, "a": {"distance": 2, "due": [3]}},
        # a nearer source without a ready job is skipped
        {"empty": {"distance": 0}, "full": {"distance": 5, "due": [1]}},
        # nothing ready anywhere: the nearest source, ties by identity
        {"z": {"distance": 3}, "y": {"distance": 3}, "x": {"distance": 4}},
    ]
    nr1 = create_nearest(rank=1)
    for sources in cases:
        shop = Shop(sources)
        candidates = tuple(BaseCandidate(f"id:{o}", (o,)) for o in sources)
        decision = BaseDecision(0, "dispatcher", "agv", "pickup", candidates)
        assert pick(monkeypatch, shop) == nr1(shop, decision, candidates)


def test_reserved_drops_the_least_slack_job_of_a_source(monkeypatch):
    # Two ready jobs, one claimed: EDD sees only the later one.
    sources = {
        "two": {"distance": 1, "due": [1, 50], "coming": ["v1"]},
        "one": {"distance": 5, "due": [20]},
    }
    assert pick(monkeypatch, Shop(sources), rule="EDD") == "id:two"
    assert pick(monkeypatch, Shop(sources), rule="EDD", reserved=True) == "id:one"


def test_release_control_puts_the_entrance_first_only_below_the_wip_cap(monkeypatch):
    sources = {
        "post": {"distance": 1, "due": [5]},
        "entry": {"distance": 9, "due": [50, 60], "entry": True},
    }
    # 10 released, 2 waiting at the entrance, 1 done: 7 in the shop.
    shop = Shop(sources, released=10, completed=1, machines=4)
    assert pick(monkeypatch, shop) == "id:post"
    assert pick(monkeypatch, shop, release_wip=2) == "id:entry"
    assert pick(monkeypatch, shop, release_wip=1.75) == "id:post"
    sources["entry"]["coming"] = ["v1"]
    assert (
        pick(monkeypatch, Shop(sources, released=10, completed=1), release_wip=2)
        == "id:post"
    )
    with pytest.raises(ValueError):
        dispatch.create_pickup(release_wip=0)


def test_guard_prepositions_at_an_empty_source_before_an_undeliverable_one(monkeypatch):
    sources = {
        "stuck": {"distance": 1, "due": [5], "closed": [0]},
        "empty": {"distance": 3},
        "ok": {"distance": 9, "due": [7]},
    }
    assert pick(monkeypatch, Shop(sources), guard=True) == "id:ok"
    del sources["ok"]
    assert pick(monkeypatch, Shop(sources), guard=True) == "id:empty"
    assert pick(monkeypatch, Shop(sources)) == "id:stuck"


def test_no_candidate_is_unavailable_and_other_decisions_are_rejected(monkeypatch):
    rule = dispatch.create_pickup()
    assert rule(None, BaseDecision(0, "dispatcher", "agv", "pickup", ()), ()) is None
    with pytest.raises(ValueError, match="pickup"):
        rule(None, BaseDecision(0, "dispatcher", "agv", "delivery", ()), ())
    with pytest.raises(ValueError):
        dispatch.create_pickup(rule="OTHER")


def delivery_facts(destinations):
    return SimpleNamespace(
        agvs={"agv": {"cell": (0, 0)}},
        routes=SimpleNamespace(to_owner=lambda c, o: destinations[o]["distance"]),
        station={o: o for o, r in destinations.items() if "queue" in r},
        machine_state={
            o: {
                "status": "PROCESSING" if r.get("left") else "IDLE",
                "nominal": r.get("left", 0),
                "elapsed": 0,
            }
            for o, r in destinations.items()
        },
        inventory=lambda o: ("j",) * destinations[o]["queue"],
        commitments=lambda o: ("v",) * destinations[o].get("coming", 0),
    )


@pytest.mark.parametrize(
    ("rule", "expected"), [("LEAST_LOADED", "idle"), ("EARLIEST_START", "short")]
)
def test_delivery_rules(monkeypatch, rule, expected):
    destinations = {
        "idle": {"distance": 30, "queue": 1, "work": 100},
        "short": {"distance": 2, "queue": 2, "work": 20, "left": 5},
    }
    monkeypatch.setattr(
        dispatch,
        "view",
        lambda facts: SimpleNamespace(pre_work=lambda m: destinations[m]["work"]),
    )
    candidates = tuple(BaseCandidate(f"id:{o}", (o,)) for o in destinations)
    decision = BaseDecision(0, "dispatcher", "agv", "delivery", candidates)
    facts = delivery_facts(destinations)
    assert dispatch.create_delivery(rule=rule)(facts, decision, candidates) == (
        f"id:{expected}"
    )


def machine_request(jobs):
    candidates = tuple(
        BaseCandidate(f"{j}:{m}", (j, m))
        for j in jobs
        for m in ("slow", "normal", "fast")
    )
    return SimpleNamespace(
        group="machine",
        stage="process",
        candidates=candidates,
        inputs={
            "machine_jobs": {
                j: {"due_ticks": d, "remaining_normal_ticks": w, "normal_ticks": 10}
                for j, (d, w) in jobs.items()
            },
            "candidates": {c.identity: {"nominal_duration": 10} for c in candidates},
        },
    )


@pytest.mark.parametrize(
    ("sequence", "job"),
    [(None, "a"), ("EDD", "a"), ("MDD", "b"), ("CR", "c"), ("SLACK", "c")],
)
def test_sequencing_menu_picks_the_job_and_keeps_the_fixed_mode(sequence, job):
    # due, remaining work: a earliest due; b smallest max(due, work);
    # c smallest due/work and due - work.
    request = machine_request({"a": (100, 150), "b": (110, 105), "c": (130, 200)})
    policy = create_policy(mode="normal", pickup="nearest", sequence=sequence)
    assert policy.choose(request) == (job, "normal")


def test_unknown_sequence_is_rejected():
    with pytest.raises(ValueError):
        create_policy(sequence="SPT")
