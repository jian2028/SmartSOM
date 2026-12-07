"""V2 observation for decision points in direct action mode (no rule projection)."""

from types import SimpleNamespace

import pytest

import smartsom.representations.v2.observation as v2_observation
from smartsom.domain.base_decisions import BaseCandidate, BaseDecision
from smartsom.representations.v2.rules import CATALOG

POINT = "dispatcher.delivery"


@pytest.fixture
def stub(monkeypatch):
    """Distinct per-candidate field values, without a simulator."""
    width = v2_observation.FEATURES[POINT]
    monkeypatch.setattr(v2_observation, "view", lambda facts: None)
    monkeypatch.setattr(v2_observation, "context", lambda v, request: (0.5,) * 3)
    monkeypatch.setattr(
        v2_observation,
        "candidate_values",
        lambda v, request, candidate, physical: tuple(
            float(ord(candidate.action[0][-1])) + i for i in range(width)
        ),
    )


def delivery(owners, rule_audit=None):
    candidates = tuple(BaseCandidate(f"id:{o}", (o,)) for o in owners)
    return BaseDecision(
        0, "dispatcher", "agv", "delivery", candidates, rule_audit=rule_audit
    )


def observe(request, **params):
    observation = v2_observation.create_observation(social={"kind": "none"}, **params)
    return observation(SimpleNamespace(component_cache={}), request)


def test_default_still_requires_rule_projection(stub):
    with pytest.raises(
        ValueError, match="V2 observation requires explicit rule projection"
    ):
        observe(delivery(("m1_pre", "m2_pre")))
    with pytest.raises(ValueError, match="direct must be a bool"):
        v2_observation.create_observation(direct="yes")


def test_direct_candidates_keep_rules_width_with_zero_rule_code(stub):
    owners = ("m1_pre", "m2_pre", "m3_pre", "out")
    rows = observe(delivery(owners), direct=True, peer="full")["candidates"]
    width = v2_observation.FEATURES[POINT]
    assert len(rows) == len(owners)
    assert {len(row) for row in rows} == {width + len(CATALOG[POINT])}
    assert all(row[width:] == (0.0,) * len(CATALOG[POINT]) for row in rows)
    hidden = observe(delivery(owners), direct=True, peer="none")["candidates"]
    assert all(
        row[i] == 0.0 for row in hidden for i in v2_observation.PEER_FIELDS[POINT]
    )


def test_rule_projected_request_is_unchanged_by_direct(stub):
    names = ("v2_NDF", "v4_ND2")
    audit = {"rules": {f"id:{o}": {"rule": n} for o, n in zip(("a", "b"), names)}}
    request = delivery(("a", "b"), rule_audit=audit)
    params = {"extension_rule": ["v4_ND2"], "peer": "full"}
    result = observe(request, **params)
    assert observe(request, direct=True, **params) == result
    # Catalog rule NDF keeps its one-hot code; the extension rule stays all-zero.
    width, catalog = v2_observation.FEATURES[POINT], CATALOG[POINT]
    ndf, nd2 = result["candidates"]
    assert ndf[width:] == tuple(float(r == "NDF") for r in catalog)
    assert nd2[width:] == (0.0,) * len(catalog)
