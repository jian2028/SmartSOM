"""PIBT traffic rule; never chooses production targets.

Priority Inheritance with Backtracking (Okumura, Machida, Defago and Tamura,
Artificial Intelligence 310, 2022) plans one step at a time. Vehicles decide in
priority order. A vehicle asks for the neighbouring cell nearest its goal; a
vehicle standing there inherits the request and must step aside first, and when
it cannot, the asker tries its next cell. A vehicle's priority grows by one each
step it is away from its goal and falls back when it stands on it.

What this module adds to the published rule is only how the simulator's public
traffic view becomes one goal cell per vehicle:

- a vehicle whose destination can serve it now heads for a port of that
  destination, also when another vehicle stands on the port. A vehicle already on
  such a port keeps it. The others choose in the previous step's priority order:
  a port no such vehicle has chosen before the nearest one, so several vehicles
  can share a goal when a destination has fewer ports than vehicles heading for
  it. A port whose occupant is in service for another destination, or is not
  itself ready, counts as free;
- every other vehicle stays where it is, or leaves a port cell for the nearest
  free road cell (its priority grows while it does), and yields to the first
  group as free agents do in the paper;
- a vehicle in service does not move this step;
- with ``approach_early`` (default off), a vehicle that has a destination which
  cannot serve it yet heads for the free road cell nearest that destination
  instead of staying put, so it waits close by without taking a port. It
  keeps its low priority and so still yields to vehicles that are ready.

The paper leaves two choices open, and both are fixed here without random
numbers. Equal priorities are ordered by rush cargo, the earlier due date and the
vehicle order, looked up again every step. Cells at equal distance are ordered by
free before occupied and then by a pattern that rotates with the tick, the one
the shared mover uses.

The paper proves that every agent reaches its goal on a graph where each pair of
adjacent cells lies on a cycle, for goals that stay fixed. Here goals are chosen
again every step and vehicles in service block a cell, so that guarantee is not
claimed for the simulator.
"""

ACTIONS = {
    (0, 0): "WAIT",
    (1, 0): "RIGHT",
    (-1, 0): "LEFT",
    (0, 1): "DOWN",
    (0, -1): "UP",
}


class PibtMover:
    def __init__(self, routes, approach_early=False):
        if not isinstance(approach_early, bool):
            raise ValueError("approach_early must be true or false")
        self.routes = routes
        self.approach_early = approach_early
        # Steps since the vehicle last stood on its goal: the paper's priority.
        self.away = {}

    def get_state(self):
        return {"away": dict(self.away)}

    def set_state(self, state):
        self.away = dict(state["away"])

    def _goals(self, vehicles, current, occupant, order):
        routes = self.routes
        port_cells = {c for ports in routes.ports.values() for c in ports}
        goals, claimed = {}, set()
        heading = [v for v in order if vehicles[v]["ready"]]
        # A vehicle already on a port of its destination keeps that port.
        for v in heading:
            if current[v] in routes.ports[vehicles[v]["owner"]]:
                goals[v] = current[v]
                claimed.add(current[v])
        for v in heading:
            if v not in goals:
                goals[v] = min(
                    routes.ports[vehicles[v]["owner"]],
                    key=lambda c: (
                        c in claimed,
                        routes.distances((c,)).get(current[v], float("inf")),
                        c,
                    ),
                )
                claimed.add(goals[v])
        for v in order:
            if v in goals:
                continue
            owner = vehicles[v]["owner"]
            if self.approach_early and owner and not vehicles[v]["service"]:
                distances = routes.distances((current[v],))
                free = [
                    c
                    for c in routes.cells
                    if c not in port_cells
                    and occupant.get(c, v) == v
                    and c in distances
                ]
                goals[v] = min(
                    free,
                    key=lambda c: (routes.to_owner(c, owner), distances[c], c),
                    default=current[v],
                )
                continue
            if vehicles[v]["service"] or current[v] not in port_cells:
                goals[v] = current[v]
                continue
            distances = routes.distances((current[v],))
            free = [
                c
                for c in routes.cells
                if c not in port_cells and c not in occupant and c in distances
            ]
            goals[v] = min(
                free,
                key=lambda c: (
                    distances[c],
                    routes.to_owner(c, owner) if owner else 0,
                    c,
                ),
                default=current[v],
            )
        return goals

    def moves(self, vehicles, tick):
        routes = self.routes
        names = list(vehicles)
        current = {v: tuple(vehicles[v]["cell"]) for v in names}
        occupant = {cell: v for v, cell in current.items()}
        # Distinct tie-breakers below one step of priority: rush cargo first, then
        # the earlier due date, then the fixed vehicle order.
        rank = {
            v: i
            for i, v in enumerate(
                sorted(
                    names,
                    key=lambda v: (
                        not vehicles[v]["rush"],
                        vehicles[v]["due"],
                        names.index(v),
                    ),
                )
            )
        }

        def priority(v):
            return (not vehicles[v]["ready"], -self.away.get(v, 0), rank[v])

        goals = self._goals(vehicles, current, occupant, sorted(names, key=priority))
        self.away = {
            v: 0 if goals[v] == current[v] else self.away.get(v, 0) + 1 for v in names
        }
        order = sorted(names, key=priority)
        following = {v: current[v] for v in names if vehicles[v]["service"]}
        taken = set(following.values())
        infinity = float("inf")

        def plan(v, asker):
            distances = routes.distances((goals[v],))
            choices = sorted(
                (*routes.neighbors[current[v]], current[v]),
                key=lambda c: (
                    distances.get(c, infinity),
                    occupant.get(c, v) != v,
                    (c[0] + 3 * c[1] + tick) % 7,
                    c,
                ),
            )
            for cell in choices:
                if cell in taken or (asker is not None and cell == current[asker]):
                    continue
                following[v] = cell
                taken.add(cell)
                other = occupant.get(cell)
                if other is not None and other not in following and not plan(other, v):
                    # The other vehicle could not step aside and keeps the cell.
                    continue
                return True
            following[v] = current[v]
            taken.add(current[v])
            return False

        for v in order:
            if v not in following:
                plan(v, None)
        if len(set(following.values())) != len(vehicles):
            raise AssertionError("Mover produced a vertex collision")
        for v, destination in following.items():
            other = occupant.get(destination)
            if other and other != v and following[other] == current[v]:
                raise AssertionError("Mover produced an edge swap")
        return {
            v: ACTIONS[(c[0] - current[v][0], c[1] - current[v][1])]
            for v, c in following.items()
        }


def create_mover(*, routes, seed=0, approach_early=False):
    return PibtMover(routes, approach_early=approach_early)


create_mover.CONTRACT = "smartsom.mover/v1"
