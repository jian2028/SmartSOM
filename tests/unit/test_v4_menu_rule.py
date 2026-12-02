"""V4 dispatcher menu rules and the LOOKAHEAD rule code in the V2 observation."""

from types import SimpleNamespace

import pytest

import smartsom.representations.v2.observation as v2_observation
import smartsom.representations.v4.rules as v4_rules
from smartsom.domain.base_decisions import BaseCandidate, BaseDecision
from smartsom.representations.v2.rules import CATALOG


def menu_rule(monkeypatch, rows, seen=None):
    """The rule over named inputs ``{owner: {...}}``, without a simulator."""

    def observe(facts, request):
        if seen is not None:
            seen.append(request.candidates)
        return {
            "candidates": {c.identity: rows[c.action[0]] for c in request.candidates}
        }

    monkeypatch.setattr(v4_rules, "create_observation", lambda: observe)
    return v4_rules.create_lookahead()


def request(stage, owners, wait=False):
    candidates = tuple(BaseCandidate(f"id:{o}", (o,)) for o in owners)
    if wait:
        candidates += (BaseCandidate("wait", ("EMPTY_WAIT",)),)
    return BaseDecision(0, "dispatcher", "agv", stage, candidates)


def pickup(distance, ready, deliverable, due=0):
    return {
        "distance": distance,
        "ready_count": ready,
        "ready_min_due": due,
        "deliverable_count": deliverable,
    }


def test_pickup_is_the_lookahead_rules_source_not_the_nearest(monkeypatch):
    rows = {"near": pickup(1, 2, 0), "far": pickup(9, 1, 1)}
    rule = menu_rule(monkeypatch, rows)
    decision = request("pickup", rows)
    assert rule(None, decision, decision.candidates) == "id:far"


def test_pickup_never_waits_and_sees_only_the_candidates_it_is_given(monkeypatch):
    # Every ready job is undeliverable: the Rule would wait where it may; the menu
    # rule is asked about ordinary candidates only and names the nearest source.
    rows = {"a": pickup(3, 1, 0), "b": pickup(1, 2, 0), "c": pickup(0, 5, 5)}
    seen = []
    rule = menu_rule(monkeypatch, rows, seen)
    decision = request("pickup", rows, wait=True)
    eligible = decision.candidates[:2]
    assert rule(None, decision, eligible) == "id:b"
    assert seen == [eligible]


def test_delivery_is_the_rules_nearest_destination_with_queue(monkeypatch):
    rows = {
        "near": {"distance": 1, "ready_count": 3},
        "free": {"distance": 2, "ready_count": 0},
    }
    rule = menu_rule(monkeypatch, rows)
    decision = request("delivery", rows)
    assert rule(None, decision, decision.candidates) == "id:free"


def test_no_candidate_means_unavailable_and_other_roles_are_rejected(monkeypatch):
    rule = menu_rule(monkeypatch, {})
    assert rule(None, request("pickup", ()), ()) is None
    machine = BaseDecision(0, "machine", "m", "process", ())
    with pytest.raises(ValueError, match="Dispatcher rule"):
        rule(None, machine, ())


def encode(monkeypatch, names, **params):
    """Rule codes of one pickup decision whose candidates were picked by ``names``."""
    point = "dispatcher.pickup"
    monkeypatch.setattr(v2_observation, "view", lambda facts: None)
    monkeypatch.setattr(v2_observation, "context", lambda v, request: ())
    monkeypatch.setattr(
        v2_observation,
        "candidate_values",
        lambda *args: (0.0,) * v2_observation.FEATURES[point],
    )
    candidates = tuple(BaseCandidate(f"rule:{name}", ("post",)) for name in names)
    decision = BaseDecision(
        0,
        "dispatcher",
        "agv",
        "pickup",
        candidates,
        rule_audit={"rules": {f"rule:{name}": {"rule": name} for name in names}},
    )
    observe = v2_observation.create_observation(social={"kind": "none"}, **params)
    rows = observe(SimpleNamespace(component_cache={}), decision)["candidates"]
    return [row[v2_observation.FEATURES[point] :] for row in rows]


def test_extension_rule_has_an_all_zero_code_and_leaves_catalog_codes(monkeypatch):
    names = ("v2_NPF", "v4_LOOKAHEAD", "v2_LPCL")
    width = len(CATALOG["dispatcher.pickup"])
    npf, extension, lpcl = encode(monkeypatch, names, extension_rule="v4_LOOKAHEAD")
    assert extension == (0.0,) * width
    assert npf == encode(monkeypatch, names[:1])[0]
    assert sum(npf) == sum(lpcl) == 1.0 and npf != lpcl


def test_a_rule_outside_the_catalog_needs_the_declaration(monkeypatch):
    with pytest.raises(ValueError):
        encode(monkeypatch, ("v4_LOOKAHEAD",))
    with pytest.raises(ValueError):
        encode(monkeypatch, ("v4_OTHER",), extension_rule="v4_LOOKAHEAD")


class Shop:
    """Sources ``{owner: {...}}`` seen from one empty vehicle, without a simulator.

    A job is named ``owner/n``; ``slack`` lists the jobs' slacks, ``closed`` the
    indices of undeliverable ones and ``to`` the PRE buffers open to each job.
    """

    def __init__(self, sources, stations=None):
        self.sources = sources
        self.stations = stations or {}
        self.agvs = {"agv": {"cell": (0, 0)}}
        self.roles = {
            o: "system_input" if row.get("entry") else "machine_post"
            for o, row in sources.items()
        }
        self.station = {o: o for o in sources} | {s: s for s in self.stations}
        self.machine_state = {
            o: {"status": "BLOCKED" if row.get("blocked") else "IDLE", "job": None}
            for o, row in sources.items()
        } | {
            s: {"status": "IDLE", "job": "x" if row.get("busy") else None}
            for s, row in self.stations.items()
        }
        self.routes = SimpleNamespace(
            to_owner=lambda cell, owner: sources[owner]["distance"]
        )

    def ready(self, owner):
        return tuple(f"{owner}/{i}" for i in range(len(self.sources[owner]["slack"])))

    def inventory(self, owner):
        return ("x",) * self.stations[owner].get("queue", 0)

    def commitments(self, owner):
        row = self.sources.get(owner) or self.stations[owner]
        return ("v",) * row.get("coming", 0)

    # The two helpers of the lookahead observation, and the V2 view.
    def open(self, job):
        owner, index = job.split("/")
        row = self.sources[owner]
        if int(index) in row.get("closed", ()):
            return ()
        return row.get("to", {}).get(int(index))

    def job(self, job):
        owner, index = job.split("/")
        return self.sources[owner]["slack"][int(index)], 0, 0

    def occupancy(self, owner):
        return self.sources[owner].get("fill", 0.0)


def pickup_rule(monkeypatch, shop, rule):
    monkeypatch.setattr(v4_rules, "open_stations", lambda facts, job: shop.open(job))
    monkeypatch.setattr(
        v4_rules, "deliverable", lambda facts, job: shop.open(job) != ()
    )
    monkeypatch.setattr(v4_rules, "view", lambda facts: shop)
    monkeypatch.setattr(
        v4_rules,
        "create_lookahead",
        lambda: lambda facts, request, candidates: "lookahead",
    )
    return v4_rules.create_pickup(rule=rule)


def chosen(monkeypatch, shop, rule):
    decision = request("pickup", shop.sources)
    return pickup_rule(monkeypatch, shop, rule)(shop, decision, decision.candidates)


def test_pickup_rules_share_the_condition_and_differ_in_priority(monkeypatch):
    shop = Shop(
        {
            # Nearest, with a ready job that has nowhere to go.
            "locked": {"distance": 0, "slack": [-9], "closed": [0], "fill": 1.0},
            "near": {"distance": 1, "slack": [50], "to": {0: ("busy",)}, "fill": 0.2},
            "urgent": {"distance": 5, "slack": [60, 3], "to": {0: ("busy",)}},
            "feeder": {"distance": 6, "slack": [40], "to": {0: ("busy", "idle")}},
            "full": {"distance": 7, "slack": [45], "to": {0: ("busy",)}, "fill": 0.9},
        },
        {"busy": {"queue": 1, "coming": 1, "busy": True}, "idle": {}},
    )
    picks = {rule: chosen(monkeypatch, shop, rule) for rule in v4_rules.PICKUP}
    assert picks["DUE"] == "id:urgent"
    assert picks["FEED"] == "id:feeder"
    assert picks["CLEAR"] == "id:full"
    assert "id:locked" not in picks.values()


def test_due_ignores_an_undeliverable_job_and_ties_go_to_the_nearer(monkeypatch):
    shop = Shop(
        {
            "far": {"distance": 4, "slack": [7]},
            "near": {"distance": 2, "slack": [7, -1], "closed": [1]},
        }
    )
    assert chosen(monkeypatch, shop, "DUE") == "id:near"
    shop.sources["far"]["distance"] = 2
    assert chosen(monkeypatch, shop, "DUE") == "id:far"


def test_feed_counts_queue_arrivals_and_the_held_job_and_leaves_exit_loads_last(
    monkeypatch,
):
    shop = Shop(
        {
            "exit": {"distance": 1, "slack": [0]},  # finished: no machine to feed
            "queued": {"distance": 2, "slack": [0], "to": {0: ("a",)}},
            "coming": {"distance": 3, "slack": [0], "to": {0: ("b",)}},
            "held": {"distance": 4, "slack": [0], "to": {0: ("c", "a")}},
        },
        {"a": {"queue": 2}, "b": {"coming": 2}, "c": {"busy": True}},
    )
    assert chosen(monkeypatch, shop, "FEED") == "id:held"
    del shop.sources["held"]
    assert chosen(monkeypatch, shop, "FEED") == "id:queued"
    shop.sources = {"exit": shop.sources["exit"]}
    assert chosen(monkeypatch, shop, "FEED") == "id:exit"


def test_clear_takes_a_blocked_machine_then_the_fullest_and_the_entry_last(
    monkeypatch,
):
    shop = Shop(
        {
            "entry": {"distance": 0, "slack": [0], "entry": True, "fill": 1.0},
            "half": {"distance": 1, "slack": [0], "fill": 0.5},
            "full": {"distance": 2, "slack": [0], "fill": 1.0},
            "blocked": {"distance": 3, "slack": [0], "fill": 0.25, "blocked": True},
        }
    )
    assert chosen(monkeypatch, shop, "CLEAR") == "id:blocked"
    del shop.sources["blocked"]
    assert chosen(monkeypatch, shop, "CLEAR") == "id:full"
    shop.sources = {"entry": shop.sources["entry"]}
    assert chosen(monkeypatch, shop, "CLEAR") == "id:entry"


def test_mix_weighs_scaled_distance_and_net_stock_equally(monkeypatch):
    sources = {
        "near": {"distance": 0, "slack": [0], "coming": 2},  # 0.5 * 0 + 0.5 * 1
        "mid": {"distance": 4, "slack": [0, 0], "coming": 1},  # 0.2 + 0.25
        "far": {"distance": 10, "slack": [0, 0, 0]},  # 0.5 * 1 + 0.5 * 0
    }
    assert chosen(monkeypatch, Shop(sources), "MIX") == "id:mid"
    # Equal stock leaves the distance, equal scores the nearer source.
    level = {o: dict(row, coming=0, slack=[0]) for o, row in sources.items()}
    assert chosen(monkeypatch, Shop(level), "MIX") == "id:near"
    one = {"only": sources["far"]}
    assert chosen(monkeypatch, Shop(one), "MIX") == "id:only"


@pytest.mark.parametrize("rule", v4_rules.PICKUP)
def test_without_a_deliverable_source_a_pickup_rule_is_lookahead(monkeypatch, rule):
    shop = Shop(
        {
            "stuck": {"distance": 1, "slack": [0], "closed": [0]},
            "empty": {"distance": 2, "slack": []},
        }
    )
    assert chosen(monkeypatch, shop, rule) == "lookahead"


def test_pickup_rules_are_named_and_only_for_the_pickup_stage(monkeypatch):
    with pytest.raises(ValueError, match="unknown V4 pickup rule"):
        v4_rules.create_pickup(rule="NPF")
    rule = pickup_rule(monkeypatch, Shop({}), "DUE")
    with pytest.raises(ValueError, match="pickup rules"):
        rule(None, request("delivery", ()), ())


def nearest_facts(distance, ready):
    return SimpleNamespace(
        agvs={"agv": {"cell": (0, 0)}},
        routes=SimpleNamespace(to_owner=lambda cell, owner: distance[owner]),
        ready=lambda owner: ready.get(owner, ()),
    )


def test_nearest_rule_ranks_ready_sources_and_destinations():
    facts = nearest_facts(
        {"a": 1, "b": 2, "c": 3, "d": 0}, {"a": ("j",), "b": ("k",), "c": ("l",)}
    )
    decision = request("pickup", "abcd")
    pick = lambda rank: v4_rules.create_nearest(rank=rank)(  # noqa: E731
        facts, decision, decision.candidates
    )
    assert [pick(1), pick(2), pick(3), pick(5)] == ["id:a", "id:b", "id:c", "id:c"]
    empty = nearest_facts({"a": 1, "d": 0}, {})
    decision = request("pickup", "ad")
    assert (
        v4_rules.create_nearest(rank=2)(empty, decision, decision.candidates) == "id:d"
    )
    decision = request("delivery", "abd")
    assert (
        v4_rules.create_nearest(rank=2)(facts, decision, decision.candidates) == "id:a"
    )
    with pytest.raises(ValueError):
        v4_rules.create_nearest(rank=0)


@pytest.mark.parametrize("peer", ["none", "full", "cand", "dest"])
def test_peer_layout_zeroes_peer_fields_only_for_base(monkeypatch, peer):
    width = v2_observation.FEATURES["dispatcher.pickup"]
    monkeypatch.setattr(v2_observation, "view", lambda facts: SimpleNamespace(f=facts))
    monkeypatch.setattr(
        v2_observation, "candidate_values", lambda *a: tuple(range(1, width + 1))
    )
    monkeypatch.setattr(v2_observation, "context", lambda *a: ())
    monkeypatch.setattr(
        v2_observation, "pickup_destinations", lambda v, source: (7.0,) * 5
    )
    decision = BaseDecision(
        0,
        "dispatcher",
        "agv",
        "pickup",
        (BaseCandidate("id:a", ("a",)),),
        rule_audit={"rules": {"id:a": {"rule": "v4_NR1"}}},
    )
    facts = SimpleNamespace(component_cache={})
    observe = v2_observation.create_observation(extension_rule=["v4_NR1"], peer=peer)
    (row,) = observe(facts, decision)["candidates"]
    values = row[: v2_observation.width("dispatcher.pickup", peer)]
    assert len(row) == width + 5 + len(CATALOG["dispatcher.pickup"])
    peer_fields = set(v2_observation.PEER_FIELDS["dispatcher.pickup"])
    for i, x in enumerate(values):
        if i in peer_fields:
            assert x == (0.0 if peer in ("none", "dest") else i + 1)
        elif i >= width:
            assert x == (0.0 if peer in ("none", "cand") else 7.0)
        else:
            assert x == i + 1
    assert not any(row[len(values) :])
    unset = v2_observation.create_observation(extension_rule=["v4_NR1"])
    assert len(unset(facts, decision)["candidates"][0]) == width + len(
        CATALOG["dispatcher.pickup"]
    )
