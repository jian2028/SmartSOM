"""Development rework option: scrap_inline and restart re-release the order."""

from dataclasses import replace
from decimal import Decimal

import pytest

from smartsom.config.base_layout import base_factory
from smartsom.domain.production import (
    Demand,
    MachineCommand,
    ProductionScenario,
    ProductionStep,
)
from smartsom.domain.quality import QualityMode
from smartsom.engine.production import ProductionSimulator


def small_scenario(**kwargs):
    factory = base_factory("small")
    mode = QualityMode("normal", Decimal(1), Decimal(kwargs.pop("error_rate", "1")))
    factory = replace(
        factory,
        machines=tuple(replace(m, quality_modes=(mode,)) for m in factory.machines),
    )
    demand = Demand("demand", (ProductionStep("op", "A", 2),), release_at=0, due_at=50)
    return ProductionScenario(
        factory, (demand,), tick_limit=100, mode="finite", **kwargs
    )


def scenario(rework, error_rate="1"):
    return small_scenario(rework=rework, error_rate=error_rate)


def machine(sim):
    return next(m for m, d in sim.machines.items() if "A" in d.operation_types)


def process(sim, job):
    sim._start(machine(sim), MachineCommand(job, "normal"))
    sim._advance(sim.machine_state[machine(sim)]["remaining"])


def ship(sim, job):
    agv = next(iter(sim.agvs))
    row = sim.jobs[job]
    if row["location"] in sim.machines:
        sim._remove(job)
        sim._place(
            job,
            sim.post[row["location"]],
            next(iter(sim.storage[sim.post[row["location"]]])),
        )
    output = next(k for k in sim.storage if sim.roles[k] == "system_output")
    sim._transfer(agv, ("pickup", job, row["location"], row["slot"]))
    sim._transfer(agv, ("drop_off", job, output, next(iter(sim.storage[output]))))


def test_rework_defaults_to_none_and_rejects_unknown_designs():
    assert small_scenario().rework == "none"
    with pytest.raises(ValueError):
        scenario("repeat_operation")


def test_scrap_inline_releases_the_same_order_again_with_its_due_date():
    sim = ProductionSimulator(scenario("scrap_inline"))
    job = "demand/attempt/1"
    due = sim.demands["demand"].due_at
    process(sim, job)
    assert job not in sim.jobs
    assert sim.machine_state[machine(sim)]["status"] == "IDLE"
    assert sim.queue == ["demand/attempt/2"]
    assert sim.jobs["demand/attempt/2"]["step"] == 0
    assert sim.metrics["rework_events"] == 1 and sim.metrics["rework_orders"] == 1
    assert sim.metrics["starts_normal"] == 1
    sim._boundary()
    sim._check()
    assert sim.roles[sim.jobs["demand/attempt/2"]["location"]] == "system_input"
    assert sim.demands["demand"].due_at == due and not sim.completed


def test_restart_scraps_at_final_inspection_and_ships_only_a_good_unit():
    sim = ProductionSimulator(scenario("restart"))
    job = "demand/attempt/1"
    process(sim, job)
    assert sim.jobs[job]["defective"]
    ship(sim, job)
    assert not sim.completed and "demand" not in sim.shipment_times
    assert sim.queue == ["demand/attempt/2"] and sim.metrics["rework_events"] == 1
    sim._boundary()
    retry = "demand/attempt/2"
    process(sim, retry)
    sim.jobs[retry]["defective"] = False
    ship(sim, retry)
    sim._check()
    assert sim.completed == {"demand"} and sim._qualified_shipments == {"demand"}
    assert sim.done and sim.status == "completed"


def test_attempt_draws_are_independent_and_first_attempts_match_none():
    base = ProductionSimulator(scenario("none", "0.5"))
    other = ProductionSimulator(scenario("scrap_inline", "0.5"))
    first = [s._draw("quality", "demand/attempt/1", "op") for s in (base, other)]
    assert first[0] == first[1]
    assert other._draw("quality", "demand/attempt/2", "op") != first[1]


def test_none_keeps_a_latent_defect_and_counts_no_rework():
    sim = ProductionSimulator(scenario("none"))
    process(sim, "demand/attempt/1")
    ship(sim, "demand/attempt/1")
    assert sim.completed == {"demand"} and not sim._qualified_shipments
    assert "rework_events" not in sim.metrics and "starts_normal" not in sim.metrics
