"""Combined Rule decisions and isolated V3 authoring contracts."""

from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from smartsom.domain.base_decisions import BaseCandidate, BaseDecision
from smartsom.observations.rule_combined import create_observation
from smartsom.policies.rule import BaseRule as OriginalRule
from smartsom.policies.rule_combined import BaseRule, create_policy

ROOT = Path(__file__).resolve().parents[2]


def machine_request(jobs, modes=("slow", "normal", "fast")):
    candidates = tuple(
        BaseCandidate(f"{job}:{mode}", (job, mode)) for job in jobs for mode in modes
    )
    return BaseDecision(
        0,
        "machine",
        "machine_00",
        "process",
        candidates,
        inputs={
            "machine_jobs": jobs,
            "candidates": {
                c.identity: {
                    "nominal_duration": {"slow": 12, "normal": 10, "fast": 8}[
                        c.action[1]
                    ]
                }
                for c in candidates
            },
        },
    )


@pytest.mark.parametrize(
    "due,mode",
    [
        (-1, "fast"),
        (99, "fast"),
        (100, "normal"),
        (119, "normal"),
        (120, "slow"),
        (121, "slow"),
    ],
)
def test_critical_ratio_boundaries(due, mode):
    request = machine_request(
        {"job": {"due_ticks": due, "normal_ticks": 10, "remaining_normal_ticks": 100}}
    )
    assert create_policy().choose(request) == ("job", mode)


def test_edd_then_normal_duration_then_job_identity():
    jobs = {
        "later": {"due_ticks": 101, "normal_ticks": 1, "remaining_normal_ticks": 10},
        "longer": {"due_ticks": 100, "normal_ticks": 11, "remaining_normal_ticks": 100},
        "b": {"due_ticks": 100, "normal_ticks": 10, "remaining_normal_ticks": 100},
        "a": {"due_ticks": 100, "normal_ticks": 10, "remaining_normal_ticks": 100},
    }
    assert create_policy().choose(machine_request(jobs)) == ("a", "normal")


@pytest.mark.parametrize(
    "modes,expected", [(("normal", "slow"), "normal"), (("slow",), "slow")]
)
def test_missing_preferred_mode_uses_legal_fallback(modes, expected):
    request = machine_request(
        {"job": {"due_ticks": 0, "normal_ticks": 10, "remaining_normal_ticks": 100}},
        modes,
    )
    assert create_policy().choose(request) == ("job", expected)


@pytest.mark.parametrize(
    "group,stage",
    [
        ("dispatcher", "pickup"),
        ("dispatcher", "delivery"),
        ("pre", "accept"),
        ("post", "accept"),
        ("input", "service"),
        ("pre", "service"),
        ("post", "service"),
    ],
)
def test_non_machine_decisions_preserve_base_rule(group, stage):
    candidates = (BaseCandidate("a", ("a",)), BaseCandidate("b", ("b",)))
    if group == "dispatcher":
        candidates += (BaseCandidate("wait", ("EMPTY_WAIT",)),)
    elif stage == "accept":
        candidates += (BaseCandidate("stop", ("STOP",)),)
    values = {
        "a": {"distance": 2, "ready_count": 1, "ready_min_due": 5, "due_slack": 5},
        "b": {"distance": 1, "ready_count": 0, "ready_min_due": 0, "due_slack": 1},
    }
    request = BaseDecision(
        0, group, "owner", stage, candidates, inputs={"candidates": values}
    )
    expected = ("a",) if stage == "pickup" else ("b",)
    assert BaseRule().choose(request) == OriginalRule().choose(request) == expected


def test_remaining_work_uses_current_machine_and_fastest_capable_future_machine(
    monkeypatch,
):
    import smartsom.observations.rule_combined as module

    monkeypatch.setattr(module, "candidate_facts", lambda facts, request: {})
    future = SimpleNamespace(
        operation_type="B", work_ticks_on=lambda machine: {"m1": 11, "m2": 9}[machine]
    )
    facts = SimpleNamespace(
        tick=30,
        jobs={"job": {"demand": "d", "step": 0}},
        demands={"d": SimpleNamespace(due_at=70, steps=(object(), future))},
        machines={
            "m1": SimpleNamespace(operation_types=("B",), processing_rate_multiplier=2),
            "m2": SimpleNamespace(operation_types=("B",), processing_rate_multiplier=1),
        },
        nominal=lambda job, owner, mode: 8,
    )
    request = machine_request({"job": {}})
    observed = create_observation()(facts, request)
    assert observed["machine_jobs"] == {
        "job": {"due_ticks": 40, "normal_ticks": 8, "remaining_normal_ticks": 14}
    }


@pytest.mark.parametrize("size", ["small", "medium"])
def test_combined_authoring_only_changes_policy_and_variant(size):
    folder = ROOT / "experiments/v3" / size
    old = yaml.safe_load((folder / "rule-normal/experiment.yaml").read_text())
    new = yaml.safe_load((folder / "rule-combined/experiment.yaml").read_text())
    old["algorithm"] = new["algorithm"]
    old["tracking"]["variant"] = "rule-combined"
    assert old == new
    folder = ROOT / "configs/algorithms/v3" / size
    old = yaml.safe_load((folder / "rule.yaml").read_text())
    new = yaml.safe_load((folder / "rule-combined.yaml").read_text())
    old["production"] = new["production"]
    assert old == new
    assert (
        new["production"]["policies"]["rule"]["implementation"]["target"]
        == "smartsom.policies.rule_combined.create_policy"
    )
