"""Explicit traffic construction, independent of production policy selection."""

from smartsom.config.components import construct


def build_mover(options, routes, seed=0):
    mover = construct(options.traffic.mover, routes=routes, seed=seed)
    return validate_mover(mover)


def bind_mover(core, mover):
    """Tell the physics whether this mover's vehicles share cells.

    Only the interference-free control declares it; every traffic rule keeps one
    vehicle per cell. Call it wherever a mover is attached to a simulator.
    """
    core.shared_cells = getattr(mover, "shared_cells", False) is True
    return mover


def validate_mover(mover):
    if any(
        not callable(getattr(mover, n, None))
        for n in ("moves", "get_state", "set_state")
    ):
        raise ValueError("mover requires moves/get_state/set_state")
    return mover
