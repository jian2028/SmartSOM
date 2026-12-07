"""V2 observation peer levels: exact masks, unchanged widths and unchanged legacy levels."""

from types import SimpleNamespace

import pytest

import smartsom.representations.v2.observation as v2
from smartsom.domain.base_decisions import BaseCandidate, BaseDecision
from smartsom.representations.v2.rules import CATALOG

POINTS = tuple(v2.FEATURES)
EXTRA = 5


@pytest.fixture
def stub(monkeypatch):
    """Nonzero, distinct field values for every decision point, without a simulator."""
    monkeypatch.setattr(v2, "view", lambda facts: None)
    monkeypatch.setattr(v2, "context", lambda v, request: (0.5,))
    monkeypatch.setattr(
        v2,
        "candidate_values",
        lambda v, request, candidate, physical: tuple(
            1.0 + i for i in range(v2.FEATURES[request.group + "." + request.stage])
        ),
    )
    monkeypatch.setattr(
        v2, "pickup_destinations", lambda v, source: tuple(101.0 + i for i in range(5))
    )


def request(point, rule_audit=None):
    group, stage = point.split(".")
    candidates = (BaseCandidate("id:a", ("a", "normal")),)
    return BaseDecision(0, group, "owner", stage, candidates, rule_audit=rule_audit)


def row(point, peer, *, direct=True, rule_audit=None):
    observe = v2.create_observation(social={"kind": "none"}, peer=peer, direct=direct)
    rows = observe(SimpleNamespace(component_cache={}), request(point, rule_audit))[
        "candidates"
    ]
    return rows[0][: len(rows[0]) - len(CATALOG[point])]


def raw(point, peer):
    values = tuple(1.0 + i for i in range(v2.FEATURES[point]))
    if peer and point == "dispatcher.pickup":
        values += tuple(101.0 + i for i in range(EXTRA))
    return values


def zeros(point, peer):
    return {i for i, x in enumerate(row(point, peer)) if x == 0.0}


def legacy_hidden(point, peer):
    """The masks of the five pre-existing values, written out independently."""
    hidden = set()
    if peer in ("none", "dest"):
        hidden |= {
            "dispatcher.pickup": {11, 12, 13, 14, 15},
            "dispatcher.delivery": {4, 5, 6, 7, 8, 11, 12},
        }.get(point, set())
    if peer in ("none", "cand") and point == "dispatcher.pickup":
        hidden |= set(range(18, 18 + EXTRA))
    return hidden


@pytest.mark.parametrize("peer", [None, "none", "full", "cand", "dest"])
@pytest.mark.parametrize("point", POINTS)
def test_existing_levels_unchanged(stub, point, peer):
    expected = tuple(
        0.0 if i in legacy_hidden(point, peer) else x
        for i, x in enumerate(raw(point, peer))
    )
    assert row(point, peer) == expected


def test_existing_levels_unchanged_with_rule_projection(stub):
    point = "dispatcher.delivery"
    audit = {"rules": {"id:a": {"rule": "v2_NDF"}}}
    for peer in (None, "none", "full", "cand", "dest"):
        projected = row(point, peer, direct=False, rule_audit=audit)
        assert projected == row(point, peer)


LOCAL = {
    "dispatcher.pickup": {11, 12, 13, 14, 15, 18, 19, 20, 21, 22},
    "dispatcher.delivery": {4, 5, 6, 7, 8, 11, 12},
    "post.service": {3, 4},
    "input.service": {3, 4},
}
BUFFER = {
    "dispatcher.pickup": {11, 12, 13, 14, 15, 20, 21, 22},
    "dispatcher.delivery": {4, 5, 6, 11, 12},
    "post.service": {4},
    "input.service": {4},
}


@pytest.mark.parametrize(("peer", "masks"), [("local", LOCAL), ("buffer", BUFFER)])
@pytest.mark.parametrize("point", POINTS)
def test_new_level_masks(stub, point, peer, masks):
    values = row(point, peer)
    assert len(values) == v2.width(point, peer) == len(raw(point, "full"))
    assert zeros(point, peer) == masks.get(point, set())
    kept = [i for i in range(len(values)) if i not in masks.get(point, set())]
    assert all(values[i] == raw(point, "full")[i] for i in kept)


def test_local_is_none_plus_service_downstream(stub):
    for point in POINTS:
        extra = {3, 4} if point in ("post.service", "input.service") else set()
        assert zeros(point, "local") == zeros(point, "none") | extra


def test_unknown_level_rejected():
    with pytest.raises(ValueError, match="peer must be"):
        v2.create_observation(peer="strict")
