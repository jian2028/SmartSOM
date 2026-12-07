"""PIBT mover: the published one-step rule on the simulator's traffic view."""

import random
from collections import deque
from types import SimpleNamespace

import pytest

from smartsom.domain.production import MOVES
from smartsom.traffic import validate_mover
from smartsom.traffic.pibt_mover import PibtMover, create_mover
from smartsom.traffic.rule_mover import SharedMover

IDLE = {"owner": None, "ready": False, "service": False, "rush": False, "due": 0.0}


def grid_routes(ports, width, height, blocked=()):
    cells = tuple(
        (x, y) for x in range(width) for y in range(height) if (x, y) not in blocked
    )
    neighbors = {
        c: tuple(
            n
            for n in (
                (c[0] + 1, c[1]),
                (c[0] - 1, c[1]),
                (c[0], c[1] + 1),
                (c[0], c[1] - 1),
            )
            if n in cells
        )
        for c in cells
    }

    def distances(goals):
        found = dict.fromkeys(goals, 0)
        queue = deque(goals)
        while queue:
            c = queue.popleft()
            for n in neighbors[c]:
                if n not in found:
                    found[n] = found[c] + 1
                    queue.append(n)
        return found

    return SimpleNamespace(
        cells=cells,
        ports=ports,
        neighbors=neighbors,
        distances=distances,
        to_owner=lambda cell, owner: distances(tuple(ports[owner]))[cell],
    )


def ring(ports):
    """A one-cell-wide loop of eight cells: no room to pass anywhere."""
    return grid_routes(ports, 3, 3, blocked={(1, 1)})


def heading(cell, owner, **extra):
    return {**IDLE, "cell": cell, "owner": owner, "ready": True, **extra}


def step(mover, vehicles, tick):
    before = {v: a["cell"] for v, a in vehicles.items()}
    actions = mover.moves(vehicles, tick)
    assert set(actions) == set(vehicles)
    for vehicle, action in actions.items():
        x, y = vehicles[vehicle]["cell"]
        dx, dy = MOVES.get(action, (0, 0))
        vehicles[vehicle]["cell"] = (x + dx, y + dy)
        assert vehicles[vehicle]["cell"] in mover.routes.neighbors
    after = {v: a["cell"] for v, a in vehicles.items()}
    assert len(set(after.values())) == len(vehicles)
    for a in vehicles:
        for b in vehicles:
            assert a == b or not (after[a] == before[b] and after[b] == before[a])
    return actions


def visited_goals(mover, vehicles, goals, ticks):
    seen = {v for v in goals if vehicles[v]["cell"] == goals[v]}
    for tick in range(ticks):
        step(mover, vehicles, tick)
        seen |= {v for v in goals if vehicles[v]["cell"] == goals[v]}
    return seen


def test_factory_declares_the_mover_contract():
    assert create_mover.CONTRACT == "smartsom.mover/v1"
    mover = validate_mover(create_mover(routes=ring({}), seed=3))
    assert isinstance(mover, PibtMover)


def test_mover_is_selected_through_the_algorithm_document():
    from smartsom.config.base_diagnostic import BaseAlgorithm
    from smartsom.traffic import build_mover
    from tests.helpers.algorithm import algorithm_document

    document = algorithm_document({"method": "rule"})
    document["traffic"]["mover"] = {
        "target": "smartsom.traffic.pibt_mover.create_mover"
    }
    mover = build_mover(BaseAlgorithm.model_validate(document), ring({}))
    assert isinstance(mover, PibtMover)


def port_standoff():
    """A vehicle that has finished at a port faces the one waiting to enter.

    The leaving vehicle's only short way out is the cell of the waiting vehicle,
    whose cargo is the more urgent.
    """
    routes = ring({"buffer": [(0, 0)], "next": [(2, 0)]})
    vehicles = {
        "leaving": heading((0, 0), "next"),
        "waiting": heading((1, 0), "buffer", due=-50),
    }
    return routes, vehicles, {"leaving": (2, 0), "waiting": (0, 0)}


def test_the_waiting_vehicle_enters_the_port_and_the_other_steps_aside():
    routes, vehicles, _ = port_standoff()
    step(PibtMover(routes), vehicles, 0)
    assert vehicles["waiting"]["cell"] == (0, 0)
    assert vehicles["leaving"]["cell"] == (0, 1)


def test_both_vehicles_of_a_port_standoff_reach_their_goals():
    routes, vehicles, goals = port_standoff()
    assert visited_goals(PibtMover(routes), vehicles, goals, 16) == set(goals)


def test_the_shared_rule_never_resolves_the_same_port_standoff():
    routes, vehicles, goals = port_standoff()
    mover = SharedMover(routes, claim_resting_ports=True)
    assert visited_goals(mover, vehicles, goals, 40) == set()
    assert vehicles["leaving"]["cell"] == (0, 0)
    assert vehicles["waiting"]["cell"] == (1, 0)


def test_head_on_vehicles_in_a_one_cell_aisle_both_reach_their_goals():
    routes = ring({"left": [(0, 1)], "right": [(2, 1)]})
    vehicles = {
        "eastbound": heading((0, 0), "right"),
        "westbound": heading((2, 0), "left"),
    }
    goals = {"eastbound": (2, 1), "westbound": (0, 1)}
    assert visited_goals(PibtMover(routes), vehicles, goals, 16) == set(goals)


@pytest.mark.parametrize("ready", [True, False])
def test_a_vehicle_in_service_is_never_moved(ready):
    """It holds the only short way of a vehicle that outranks it."""
    routes = ring({"buffer": [(0, 2)], "far": [(2, 0)]})
    vehicles = {
        "serving": {**IDLE, "cell": (1, 0), "owner": "buffer", "service": True},
        "passing": heading((0, 0), "far", due=-50),
    }
    vehicles["serving"]["ready"] = ready
    mover = PibtMover(routes)
    mover.set_state({"away": {"passing": 9}})
    step(mover, vehicles, 0)
    assert vehicles["serving"]["cell"] == (1, 0)
    assert vehicles["passing"]["cell"] == (0, 0)
    assert mover.away["serving"] == (1 if ready else 0)


def test_a_vehicle_in_service_on_a_port_is_not_asked_to_leave_it():
    routes = grid_routes({"buffer": [(0, 0)]}, 2, 2)
    vehicles = {"serving": {**IDLE, "cell": (0, 0), "owner": "buffer", "service": True}}
    mover = PibtMover(routes)
    step(mover, vehicles, 0)
    assert vehicles["serving"]["cell"] == (0, 0)
    # Its goal is its own cell, so it gains no priority while it is served.
    assert mover.away["serving"] == 0


def test_a_vehicle_without_a_servable_destination_stays_off_ports():
    routes = grid_routes({"buffer": [(0, 0)], "other": [(3, 2)]}, 4, 3)
    vehicles = {
        "idle": {**IDLE, "cell": (2, 1)},
        "on_port": {**IDLE, "cell": (0, 0)},
        "not_yet": {**IDLE, "cell": (3, 2), "owner": "buffer"},
    }
    mover = PibtMover(routes)
    step(mover, vehicles, 0)
    assert vehicles["idle"]["cell"] == (2, 1)
    assert vehicles["on_port"]["cell"] in {(1, 0), (0, 1)}
    assert vehicles["not_yet"]["cell"] in {(2, 2), (3, 1)}
    assert all(a == "WAIT" for a in step(mover, vehicles, 1).values())


def test_leaving_a_port_goes_to_the_nearest_road_cell_then_towards_the_destination():
    routes = grid_routes({"here": [(1, 1)], "buffer": [(2, 2)]}, 3, 3)
    vehicles = {"not_yet": {**IDLE, "cell": (1, 1), "owner": "buffer"}}
    step(PibtMover(routes), vehicles, 0)
    # Four road cells are one step away; two of them are nearer the destination.
    assert vehicles["not_yet"]["cell"] == (1, 2)
    routes = grid_routes({"x": [(1, 0)], "y": [(2, 0)], "buffer": [(4, 0)]}, 5, 2)
    vehicles = {"not_yet": {**IDLE, "cell": (1, 0), "owner": "buffer"}}
    step(PibtMover(routes), vehicles, 0)
    # The nearest road cell, not the one nearest the destination.
    assert vehicles["not_yet"]["cell"] == (0, 0)


def test_leaving_a_port_never_aims_at_another_port_or_an_occupied_cell():
    routes = grid_routes({"x": [(0, 0)], "y": [(0, 1)]}, 3, 2)
    vehicles = {"idle": {**IDLE, "cell": (0, 0)}}
    step(PibtMover(routes), vehicles, 0)
    assert vehicles["idle"]["cell"] == (1, 0)
    routes = grid_routes({"x": [(0, 0)]}, 3, 2)
    vehicles = {
        "idle": {**IDLE, "cell": (0, 0)},
        "parked": {**IDLE, "cell": (0, 1)},
    }
    step(PibtMover(routes), vehicles, 0)
    assert vehicles["idle"]["cell"] == (1, 0)
    assert vehicles["parked"]["cell"] == (0, 1)


def test_a_vehicle_with_a_servable_destination_goes_before_one_without():
    routes = grid_routes({"here": [(0, 0)], "far": [(0, 1)]}, 3, 2)
    vehicles = {
        "leaving": {**IDLE, "cell": (0, 0)},
        "loaded": heading((2, 0), "far"),
    }
    mover = PibtMover(routes)
    mover.set_state({"away": {"leaving": 3, "loaded": 0}})
    step(mover, vehicles, 0)
    # Both want (1, 0); the vehicle leaving the port has been away longer.
    assert vehicles["loaded"]["cell"] == (1, 0)
    assert vehicles["leaving"]["cell"] == (0, 0)


def test_a_single_vehicle_heads_for_the_nearer_port_then_the_first_in_cell_order():
    routes = grid_routes({"buffer": [(4, 0), (0, 0)]}, 5, 1)
    vehicles = {"loaded": heading((3, 0), "buffer")}
    step(PibtMover(routes), vehicles, 0)
    assert vehicles["loaded"]["cell"] == (4, 0)
    vehicles = {"loaded": heading((2, 0), "buffer")}
    step(PibtMover(routes), vehicles, 0)
    assert vehicles["loaded"]["cell"] == (1, 0)


def test_ports_are_chosen_in_priority_order():
    routes = grid_routes({"buffer": [(0, 0), (4, 0)]}, 5, 2)
    vehicles = {
        "near": heading((1, 0), "buffer"),
        "waited": heading((1, 1), "buffer"),
    }
    mover = PibtMover(routes)
    mover.set_state({"away": {"near": 1, "waited": 5}})
    for tick in range(6):
        step(mover, vehicles, tick)
    assert vehicles["waited"]["cell"] == (0, 0)
    assert vehicles["near"]["cell"] == (4, 0)


def test_among_equally_near_cells_a_free_one_is_asked_for_first():
    routes = grid_routes({"far": [(1, 1)]}, 2, 2)
    vehicles = {
        "loaded": heading((0, 0), "far"),
        "parked": {**IDLE, "cell": (1, 0)},
    }
    # At tick 0 the rotating pattern alone would pick the occupied cell (1, 0).
    step(PibtMover(routes), vehicles, 0)
    assert vehicles["loaded"]["cell"] == (0, 1)
    assert vehicles["parked"]["cell"] == (1, 0)


def test_equally_near_free_cells_rotate_with_the_tick():
    def first_step(tick):
        vehicles = {"loaded": heading((0, 0), "far")}
        step(PibtMover(grid_routes({"far": [(1, 1)]}, 2, 2)), vehicles, tick)
        return vehicles["loaded"]["cell"]

    assert first_step(0) == (1, 0)
    assert first_step(4) == (0, 1)


def test_state_is_copied_in_and_out():
    mover = PibtMover(ring({}))
    given = {"away": {"v": 2}}
    mover.set_state(given)
    given["away"]["v"] = 7
    taken = mover.get_state()
    taken["away"]["v"] = 9
    assert mover.get_state() == {"away": {"v": 2}}


def test_a_full_episode_through_the_engine_ships_every_order(monkeypatch):
    from smartsom.config.base_diagnostic import BaseAlgorithm, BaseWorkload
    from smartsom.config.base_layout import base_factory
    from smartsom.experiments.reservation_runtime import episode
    from smartsom.policies.rule import BaseRule
    from tests.helpers.algorithm import algorithm_document

    document = algorithm_document({"method": "rule"})
    document["traffic"]["mover"] = {
        "target": "smartsom.traffic.pibt_mover.create_mover"
    }
    calls = []
    moves = PibtMover.moves
    monkeypatch.setattr(
        PibtMover, "moves", lambda self, *a: calls.append(1) or moves(self, *a)
    )
    workload = BaseWorkload(
        schema="smartsom.base-workload/v1",
        orders=8,
        initial_orders=4,
        mean_interarrival=4,
        base_ticks=dict.fromkeys("ABCD", 2),
    )
    report, rewards, _ = episode(
        base_factory("small"),
        workload,
        BaseAlgorithm.model_validate(document),
        BaseRule("rule", 3),
        42,
        "normal",
        2000,
    )
    assert report["completed"] == 8
    assert report["protocol"]["physical_ticks"] == len(rewards) == report["tick"]
    assert len(calls) > 50


def test_a_resting_vehicle_yields_to_one_with_a_servable_destination():
    routes = ring({"far": [(2, 0)]})
    vehicles = {
        "resting": {**IDLE, "cell": (1, 0), "due": -500, "rush": True},
        "loaded": heading((0, 0), "far"),
    }
    step(PibtMover(routes), vehicles, 0)
    assert vehicles["loaded"]["cell"] == (1, 0)
    assert vehicles["resting"]["cell"] == (2, 0)


def test_a_second_vehicle_takes_the_free_port_of_the_same_destination():
    routes = grid_routes({"buffer": [(0, 0), (3, 0)]}, 4, 3)
    vehicles = {
        "first": heading((0, 0), "buffer"),
        "second": heading((1, 1), "buffer", due=-50),
    }
    mover = PibtMover(routes)
    for tick in range(4):
        step(mover, vehicles, tick)
    assert vehicles["first"]["cell"] == (0, 0)
    assert vehicles["second"]["cell"] == (3, 0)


def test_priority_grows_away_from_the_goal_and_resets_on_it():
    routes = ring({"far": [(2, 0)]})
    vehicles = {"loaded": heading((0, 0), "far"), "idle": {**IDLE, "cell": (1, 2)}}
    mover = PibtMover(routes)
    seen = []
    for tick in range(4):
        step(mover, vehicles, tick)
        seen.append((mover.away["loaded"], mover.away["idle"]))
    assert seen == [(1, 0), (2, 0), (0, 0), (0, 0)]


def test_the_vehicle_that_waited_longer_goes_first():
    routes = ring({"a": [(2, 0)], "b": [(0, 0)]})
    vehicles = {
        "long": heading((0, 0), "a"),
        "urgent": heading((2, 0), "b", due=-500, rush=True),
    }
    mover = PibtMover(routes)
    mover.set_state({"away": {"long": 9, "urgent": 2}})
    step(mover, vehicles, 0)
    assert vehicles["long"]["cell"] == (1, 0)
    assert vehicles["urgent"]["cell"] == (2, 0)
    step(mover, vehicles, 1)
    assert vehicles["long"]["cell"] == (2, 0)
    assert vehicles["urgent"]["cell"] == (2, 1)


def test_rush_then_due_date_break_equal_priorities():
    def first_mover(**urgent):
        routes = ring({"a": [(2, 0)], "b": [(0, 0)]})
        vehicles = {
            "plain": heading((0, 0), "a"),
            "other": heading((2, 0), "b", **urgent),
        }
        step(PibtMover(routes), vehicles, 0)
        return "other" if vehicles["other"]["cell"] == (1, 0) else "plain"

    assert first_mover() == "plain"
    assert first_mover(due=-1) == "other"
    assert first_mover(rush=True, due=5) == "other"


def test_state_round_trip_reproduces_the_following_moves():
    routes = grid_routes({"a": [(0, 0)], "b": [(4, 3)], "c": [(4, 0)]}, 5, 4)
    start = {
        "v1": heading((4, 3), "a"),
        "v2": heading((0, 0), "b"),
        "v3": heading((2, 2), "c", due=-5),
        "v4": {**IDLE, "cell": (2, 1)},
    }
    first = PibtMover(routes)
    vehicles = {v: dict(a) for v, a in start.items()}
    for tick in range(3):
        step(first, vehicles, tick)
    state = first.get_state()
    second = PibtMover(routes)
    second.set_state(state)
    copy = {v: dict(a) for v, a in vehicles.items()}
    assert state == {"away": {"v1": 3, "v2": 3, "v3": 3, "v4": 0}}
    for tick in range(3, 9):
        assert step(first, vehicles, tick) == step(second, copy, tick)


@pytest.mark.parametrize("seed", range(40))
def test_every_vehicle_visits_its_fixed_goal_within_the_published_bound(seed):
    """Okumura et al. 2022, Theorem 1, on floors where every edge lies on a cycle."""
    rng = random.Random(seed)
    width, height = rng.choice(((3, 3), (4, 3), (5, 4), (6, 5)))
    blocked = {(1, 1)} if (width, height) == (3, 3) or rng.random() < 0.5 else set()
    routes = grid_routes({}, width, height, blocked=blocked)
    count = rng.randint(2, min(8, len(routes.cells) - 1))
    starts = rng.sample(routes.cells, count)
    targets = rng.sample(routes.cells, count)
    for index, target in enumerate(targets):
        routes.ports[f"owner{index}"] = [target]
    vehicles = {
        f"v{index}": heading(starts[index], f"owner{index}", due=rng.randint(-9, 9))
        for index in range(count)
    }
    goals = {f"v{index}": targets[index] for index in range(count)}
    diameter = max(max(routes.distances((c,)).values()) for c in routes.cells)
    seen = visited_goals(PibtMover(routes), vehicles, goals, diameter * count)
    assert seen == set(goals)


def test_approach_early_waits_on_the_free_road_cell_nearest_the_destination():
    routes = grid_routes({"m": [(4, 0)], "other": [(0, 2)]}, 5, 3)
    waiting = {**IDLE, "cell": (0, 0), "owner": "m"}
    vehicles = {"w": dict(waiting)}
    for tick in range(10):
        step(PibtMover(routes), vehicles, tick)
    assert vehicles["w"]["cell"] == (0, 0)
    mover = create_mover(routes=routes, approach_early=True)
    vehicles = {"w": dict(waiting)}
    for tick in range(10):
        step(mover, vehicles, tick)
    # Next to the port, never on it nor on another destination's port.
    assert vehicles["w"]["cell"] in ((3, 0), (4, 1))
    with pytest.raises(ValueError, match="approach_early"):
        create_mover(routes=routes, approach_early="false")


def test_an_early_vehicle_yields_the_way_to_a_ready_one():
    routes = ring({"m": [(2, 0)], "src": [(0, 2)]})
    vehicles = {
        "early": {**IDLE, "cell": (1, 0), "owner": "m"},
        "ready": heading((0, 0), "m"),
    }
    mover = PibtMover(routes, approach_early=True)
    assert visited_goals(mover, vehicles, {"ready": (2, 0)}, 12) == {"ready"}
    assert vehicles["early"]["cell"] != (2, 0) or vehicles["ready"]["cell"] == (2, 0)
