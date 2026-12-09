"""Pilot potential-based reward shaping (outside repo), Ng et al. 1999 style.

Phi(s) = -C * W(s) / orders, with W = remaining processing ticks of all jobs in the
system: standard (mode-independent, fastest capable machine) work of not-yet-started
operations, plus the ACTUAL remaining ticks (nominal - elapsed) of operations that are
being processed. Choosing a faster mode therefore lowers W at the decision itself, so
the time saving is credited in the same step as the expected quality cost.

F = Phi(s') - Phi(s) with gamma = 1 telescopes over the episode, so the optimal policy
of the original objective is unchanged (only learning dynamics change).

C is set from NORMAL-mode rule data only: total overdue ticks / total machine
processing ticks (small: ~647.7k / 63.1k = ~10). Enabled by env PILOT_SHAPING_C.
"""

import math
import os

from smartsom.engine import base_protocol as _bp

C = float(os.environ.get("PILOT_SHAPING_C", "0"))
STATS = {"calls": 0, "mismatch": 0, "total": 0.0}
_cache = {"core": None, "rest": {}}


def _op_standard(core, op):
    machines = [m for m, spec in core.machines.items()
                if op.operation_type in spec.operation_types]
    if type(op) is _bp.ProductionStep and _bp.ProductionStep.work_ticks_on is _bp._NATIVE_WORK:
        return float(_bp._minimum_standard_work(
            op, tuple((m, float(core.machines[m].processing_rate_multiplier)) for m in machines)))
    return float(min(
        max(1, math.ceil(float(op.work_ticks_on(m)) / float(core.machines[m].processing_rate_multiplier)))
        for m in machines))


def _rest(core, demand, step):
    if _cache["core"] is not core:
        _cache["core"], _cache["rest"] = core, {}
    key = (demand, step)
    rest = _cache["rest"]
    if key not in rest:
        steps = core.demands[demand].steps
        rest[key] = sum(_op_standard(core, op) for op in steps[step:]) if step < len(steps) else 0.0
    return rest[key]


def remaining_ticks(core):
    work = 0.0
    shipped = core.shipped
    for row in core.jobs.values():
        if row["demand"] in shipped:
            continue
        work += _rest(core, row["demand"], row["step"])
    for state in core.machine_state.values():
        if state["status"] != "PROCESSING" or not state["job"]:
            continue
        row = core.jobs[state["job"]]
        d, s = row["demand"], row["step"]
        standard_op = _rest(core, d, s) - _rest(core, d, s + 1)
        work += max(0, state["nominal"] - state["elapsed"]) - standard_op
    return work


def phi(orders, tick):
    """Potential of the live training sim, or None if it cannot be identified."""
    from pilot.teacher_patch import CTRL

    c = CTRL.get("c")
    STATS["calls"] += 1
    if c is None or c.core.tick != tick:
        STATS["mismatch"] += 1
        return None
    return -C * remaining_ticks(c.core) / orders
