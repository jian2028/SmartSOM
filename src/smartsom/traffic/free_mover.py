"""Traffic control without vehicle interference; never chooses production targets.

A comparison arm, not a traffic rule: it reproduces the transport model of a
travel-time matrix on the grid floor. A vehicle takes one step per tick along a
shortest path to the nearest port of its destination and neither blocks nor is
blocked by another vehicle. The mover declares ``shared_cells``, which tells the
physics to let vehicles stand on the same cell and pass through each other; with
any other mover the physics keeps one vehicle per cell.

Nothing else changes. Loading and unloading still take a tick, buffers keep their
capacities and reservations, and several vehicles on one port cell can be served
in the same tick, so a port has no queue.

By default a vehicle moves only while its destination can serve it now, the rule
the grid movers follow. It still differs from them in four ways: vehicles do not
block each other, a port has no queue, a vehicle that is not served does not have
to leave a port, and every vehicle takes the nearest port of its destination
where a grid mover may send it to a farther free one. With ``approach_early`` it
sets off as soon as it has a destination and waits on the port, as a vehicle
does in the usual travel-time model.
"""

ACTIONS = {
    (1, 0): "RIGHT",
    (-1, 0): "LEFT",
    (0, 1): "DOWN",
    (0, -1): "UP",
}


class FreeMover:
    shared_cells = True

    def __init__(self, routes, approach_early=False):
        if not isinstance(approach_early, bool):
            # A quoted "false" in a configuration file would otherwise enable it.
            raise ValueError("approach_early must be true or false")
        self.routes = routes
        self.approach_early = approach_early

    def get_state(self):
        return {}

    def set_state(self, state):
        pass

    def moves(self, vehicles, tick):
        routes = self.routes
        result = {}
        for vehicle, row in vehicles.items():
            result[vehicle] = "WAIT"
            if row["service"] or not row["owner"]:
                continue
            if not (row["ready"] or self.approach_early):
                continue
            cell = tuple(row["cell"])
            distances = routes.distances(tuple(routes.ports[row["owner"]]))
            if distances[cell]:
                step = min(routes.neighbors[cell], key=lambda c: (distances[c], c))
                result[vehicle] = ACTIONS[(step[0] - cell[0], step[1] - cell[1])]
        return result


def create_mover(*, routes, seed=0, approach_early=False):
    return FreeMover(routes, approach_early=approach_early)


create_mover.CONTRACT = "smartsom.mover/v1"
