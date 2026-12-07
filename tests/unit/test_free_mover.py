"""Interference-free control: travel-time-matrix transport on the grid floor."""

import pytest

from smartsom.domain.production import MOVES
from smartsom.traffic import bind_mover, validate_mover
from smartsom.traffic.free_mover import FreeMover, create_mover
from tests.unit.test_pibt_mover import IDLE, grid_routes, heading, ring

TARGET = "smartsom.traffic.free_mover.create_mover"


def drive(mover, vehicles, ticks):
    """Apply the mover's actions with no interference; return the cells visited."""
    seen = {v: [a["cell"]] for v, a in vehicles.items()}
    for tick in range(ticks):
        actions = mover.moves(vehicles, tick)
        assert set(actions) == set(vehicles)
        for vehicle, action in actions.items():
            x, y = vehicles[vehicle]["cell"]
            dx, dy = MOVES.get(action, (0, 0))
            vehicles[vehicle]["cell"] = (x + dx, y + dy)
            assert vehicles[vehicle]["cell"] in mover.routes.neighbors
            seen[vehicle].append(vehicles[vehicle]["cell"])
    return seen


def test_factory_declares_the_mover_contract_and_shared_cells():
    assert create_mover.CONTRACT == "smartsom.mover/v1"
    mover = validate_mover(create_mover(routes=ring({}), seed=3))
    assert isinstance(mover, FreeMover)
    assert mover.shared_cells is True
    assert mover.approach_early is False


def test_mover_and_its_option_are_selected_through_the_algorithm_document():
    from smartsom.config.base_diagnostic import BaseAlgorithm
    from smartsom.traffic import build_mover
    from tests.helpers.algorithm import algorithm_document

    document = algorithm_document({"method": "rule"})
    document["traffic"]["mover"] = {
        "target": TARGET,
        "params": {"approach_early": True},
    }
    mover = build_mover(BaseAlgorithm.model_validate(document), ring({}))
    assert isinstance(mover, FreeMover)
    assert mover.approach_early is True


@pytest.mark.parametrize("value", ["false", 0, 1, None])
def test_the_option_must_be_a_boolean(value):
    with pytest.raises(ValueError, match="approach_early"):
        create_mover(routes=ring({}), approach_early=value)


def test_vehicles_pass_through_each_other_and_arrive_in_the_shortest_time():
    # One-cell corridor: the two vehicles have to swap ends.
    routes = grid_routes({"left": [(0, 0)], "right": [(5, 0)]}, 6, 1)
    vehicles = {
        "east": heading((0, 0), "right"),
        "west": heading((5, 0), "left"),
        "also_east": heading((0, 0), "right"),
    }
    seen = drive(create_mover(routes=routes), vehicles, 7)
    assert seen["east"] == seen["also_east"]
    assert seen["east"][:6] == [(x, 0) for x in range(6)]
    assert seen["west"][:6] == [(x, 0) for x in range(5, -1, -1)]
    # On the port nobody moves again.
    assert seen["east"][5:] == [(5, 0)] * 3
    assert seen["west"][5:] == [(0, 0)] * 3


def test_a_vehicle_heads_for_the_nearest_port_and_breaks_ties_by_cell():
    routes = grid_routes({"buffer": [(0, 0), (4, 4)]}, 5, 5)
    mover = create_mover(routes=routes)
    assert mover.moves({"v": heading((1, 0), "buffer")}, 0) == {"v": "LEFT"}
    assert mover.moves({"v": heading((4, 2), "buffer")}, 0) == {"v": "DOWN"}
    # (2, 1) and (1, 2) are both three steps from (0, 0): the smaller cell wins,
    # on every tick.
    for tick in range(8):
        assert mover.moves({"v": heading((2, 2), "buffer")}, tick) == {"v": "LEFT"}


def test_blocked_cells_are_driven_around():
    routes = grid_routes({"buffer": [(2, 0)]}, 3, 3, blocked={(1, 0), (1, 1)})
    seen = drive(create_mover(routes=routes), {"v": heading((0, 0), "buffer")}, 6)
    assert seen["v"] == [(0, 0), (0, 1), (0, 2), (1, 2), (2, 2), (2, 1), (2, 0)]


@pytest.mark.parametrize("early", [False, True])
def test_waiting_follows_the_destination_unless_it_approaches_early(early):
    routes = grid_routes({"buffer": [(3, 0)]}, 4, 1)
    mover = create_mover(routes=routes, approach_early=early)
    vehicles = {
        "not_ready": {**IDLE, "cell": (0, 0), "owner": "buffer"},
        "no_target": {**IDLE, "cell": (1, 0)},
        "in_service": {**heading((2, 0), "buffer"), "service": True},
    }
    assert mover.moves(vehicles, 0) == {
        "not_ready": "RIGHT" if early else "WAIT",
        "no_target": "WAIT",
        "in_service": "WAIT",
    }


def test_the_mover_keeps_no_state():
    mover = create_mover(routes=ring({}))
    assert mover.get_state() == {}
    mover.set_state({})
    assert mover.get_state() == {}


WORKLOAD = {
    "schema": "smartsom.base-workload/v1",
    "orders": 8,
    "initial_orders": 4,
    "mean_interarrival": 4,
    "base_ticks": dict.fromkeys("ABCD", 2),
}


def small_core():
    from smartsom.config.base_diagnostic import BaseWorkload, generate_scenario
    from smartsom.config.base_layout import base_factory
    from smartsom.engine.production import ProductionSimulator

    scenario = generate_scenario(
        base_factory("small"), BaseWorkload(**WORKLOAD), 42, "normal", 2000
    )
    return ProductionSimulator(scenario, contract="base")


def test_only_the_control_makes_the_physics_share_cells():
    from smartsom.traffic.pibt_mover import create_mover as pibt

    core = small_core()
    assert core.shared_cells is False
    routes = core.protocol.routes
    bind_mover(core, create_mover(routes=routes))
    assert core.shared_cells is True
    bind_mover(core, pibt(routes=routes))
    assert core.shared_cells is False

    class Other:
        # Truthy, but only the exact declaration switches the physics.
        shared_cells = "yes"

    assert isinstance(bind_mover(core, Other()), Other)
    assert core.shared_cells is False


def meeting(shared):
    """Three vehicles in a row: the outer two move into the middle one's cell,
    and the middle one swaps with the left one."""
    from smartsom.domain.production import JointCommand

    core = small_core()
    core.shared_cells = shared
    left, middle, right, *others = core.agvs
    for vehicle, x in ((left, 3), (middle, 4), (right, 5)):
        core.agvs[vehicle]["cell"] = [x, 0]
    result = core.step(
        JointCommand(
            agvs=(
                (left, "RIGHT"),
                (middle, "LEFT"),
                (right, "LEFT"),
                *((v, "WAIT") for v in others),
            )
        ),
        compact=True,
    )
    cells = [tuple(core.agvs[v]["cell"]) for v in (left, middle, right)]
    rejected = [e for e in core.events if e["kind"] == "rejected"]
    return core, result, cells, rejected


def test_the_physics_rejects_swaps_and_shared_cells_by_default():
    core, _, cells, rejected = meeting(False)
    assert cells == [(3, 0), (4, 0), (5, 0)]
    assert [e["reason"] for e in rejected] == ["conflict"] * 3


def test_with_the_control_every_move_is_carried_out():
    core, _, cells, rejected = meeting(True)
    assert cells == [(4, 0), (3, 0), (4, 0)]
    assert rejected == []
    # Walls and machines still stop a vehicle.
    from smartsom.domain.production import JointCommand

    solid = next(iter(core.solids))
    vehicle = next(iter(core.agvs))
    core.agvs[vehicle]["cell"] = list(solid)
    with pytest.raises(AssertionError, match="AGV collision"):
        core.step(
            JointCommand(agvs=tuple((v, "WAIT") for v in core.agvs)), compact=True
        )


@pytest.mark.parametrize("early", [False, True])
def test_a_full_episode_through_the_engine_ships_every_order(early, monkeypatch):
    from smartsom.config.base_diagnostic import BaseAlgorithm, BaseWorkload
    from smartsom.config.base_layout import base_factory
    from smartsom.engine.production import ProductionSimulator
    from smartsom.experiments.reservation_runtime import episode
    from smartsom.policies.rule import BaseRule
    from tests.helpers.algorithm import algorithm_document

    document = algorithm_document({"method": "rule"})
    document["traffic"]["mover"] = {
        "target": TARGET,
        "params": {"approach_early": early},
    }
    shared, conflicts = [], []
    step = ProductionSimulator.step

    def watched(self, *args, **kwargs):
        result = step(self, *args, **kwargs)
        cells = [tuple(a["cell"]) for a in self.agvs.values()]
        shared.append(len(cells) - len(set(cells)))
        conflicts.extend(e for e in self.events if e["kind"] == "rejected")
        return result

    monkeypatch.setattr(ProductionSimulator, "step", watched)
    report, rewards, _ = episode(
        base_factory("small"),
        BaseWorkload(**WORKLOAD),
        BaseAlgorithm.model_validate(document),
        BaseRule("rule", 3),
        42,
        "normal",
        2000,
    )
    assert report["completed"] == 8
    assert report["protocol"]["physical_ticks"] == len(rewards) == report["tick"]
    # The run did put vehicles on one cell, and no move was ever refused.
    assert max(shared) >= 1
    assert conflicts == []


@pytest.mark.parametrize(
    "target,shares",
    [(TARGET, True), ("smartsom.traffic.pibt_mover.create_mover", False)],
)
def test_the_centralized_environment_binds_the_mover_to_the_physics(target, shares):
    from smartsom.config.base_diagnostic import (
        BaseAlgorithm,
        BaseWorkload,
        generate_scenario,
    )
    from smartsom.config.base_layout import base_factory
    from smartsom.engine.central_control import ADVANCE
    from smartsom.engine.central_environment import CentralEnvironment
    from tests.helpers.algorithm import algorithm_document

    document = algorithm_document({"method": "rule", "control": "centralized"})
    document["traffic"]["mover"] = {"target": target}
    env = CentralEnvironment(
        generate_scenario(
            base_factory("small"), BaseWorkload(**WORKLOAD), 123, "normal", 3000
        ),
        BaseAlgorithm.model_validate(document),
    )
    assert env.core.shared_cells is shares
    shared, done, cut = 0, False, False
    while not (done or cut):
        candidates = [
            c for c in env.info()["candidates"] if c.identity != ADVANCE.identity
        ]
        # A refused move raises inside step().
        _, _, done, cut, _ = env.step(
            candidates[0].identity if candidates else ADVANCE.identity
        )
        cells = [tuple(a["cell"]) for a in env.core.agvs.values()]
        shared = max(shared, len(cells) - len(set(cells)))
    assert done and len(env.core.completed) == 8
    assert (shared > 0) is shares
