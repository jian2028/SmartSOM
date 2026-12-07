"""Combined Rule inputs plus whether a job, once picked up, has somewhere to go.

A job is deliverable when it is finished (the exit always accepts) or when some
machine that is up, can do its next operation and still has station room would
take it. Room is the public station quota less the loads that are riding on a
vehicle without a destination or are being loaded right now: those were picked
up for the same machines and will claim the room first. Such a load is counted
against every machine that could take it, which errs towards waiting. Only
public facts of the current decision are read, and nothing is reserved: a job
that is deliverable now can lose its room before the vehicle arrives.

With ``context`` the observation adds, for the optional mode-rule and
pickup extensions, a few facts about other agents
(development; off by default): for each job a machine may process,
the least loaded machine for its next operation (PRE occupancy plus vehicles
heading there, PRE capacity, and whether that machine is idle with nothing
coming); this machine's POST backlog; the number of released orders not yet
completed; the number of vehicles that are not idle (holding a job, a target
or a service); and, for a pickup source whose machine is processing, the expected
ticks until it finishes (public nominal time less elapsed) and the travel ticks.
For the information-value options it also marks the machine's jobs whose
current operation is their last, and gives each delivery destination its
``destination_load``: PRE occupancy plus vehicles heading there plus one when
its machine is not idle (0 for the exit).
"""

from collections import Counter

from smartsom.observations.rule_combined import (
    create_observation as create_combined_observation,
)


def _next_stations(facts, job):
    """PRE buffers that could take the job next, or None when it is finished."""
    row = facts.jobs[job]
    steps = facts.demands[row["demand"]].steps
    if row["step"] >= len(steps):
        return None
    operation = steps[row["step"]].operation_type
    return tuple(
        facts.pre[machine]
        for machine, spec in facts.machines.items()
        if operation in spec.operation_types
        and not facts.machine_state[machine]["down"]
    )


def open_stations(facts, job):
    """PRE buffers that have room for the job now, or None when it is finished."""
    cache = facts.component_cache.setdefault("rule_lookahead", {})
    if not cache:
        floating = Counter()
        for vehicle in facts.agvs:
            row = facts.agvs[vehicle]
            service = row["service"]
            if row["job"] and row["target"] is None:
                riding = row["job"]
            elif service and service["kind"] == "pickup":
                # Not ready any more and not yet on the vehicle.
                riding = service["job"]
            else:
                continue
            floating.update(_next_stations(facts, riding) or ())
        cache.update(floating=floating, room={}, open={})
    if job not in cache["open"]:
        stations = _next_stations(facts, job)
        if stations is not None:
            room = cache["room"]
            for pre in stations:
                if pre not in room:
                    room[pre] = facts.quota(pre) - cache["floating"][pre]
            stations = tuple(pre for pre in stations if room[pre] > 0)
        cache["open"][job] = stations
    return cache["open"][job]


def deliverable(facts, job):
    return open_stations(facts, job) != ()


def _downstream(facts, job):
    """Least loaded machine for the job's next operation after this one."""
    row = facts.jobs[job]
    steps = facts.demands[row["demand"]].steps
    if row["step"] + 1 >= len(steps):
        return None
    operation = steps[row["step"] + 1].operation_type
    best = None
    for machine, spec in facts.machines.items():
        state = facts.machine_state[machine]
        if operation not in spec.operation_types or state["down"]:
            continue
        pre = facts.pre[machine]
        load = len(facts.inventory(pre)) + len(facts.commitments(pre))
        if best is None or load < best["load"]:
            best = {
                "load": load,
                "capacity": sum(facts.capacity[pre].values()),
                "starved": load == 0 and state["status"] == "IDLE",
            }
    return best


def _ready_in(facts, owner):
    """Expected ticks until the machine of a POST source finishes, else None."""
    machine = facts.station.get(owner)
    if machine is None or facts.roles[owner] != "machine_post":
        return None
    state = facts.machine_state[machine]
    if state["status"] != "PROCESSING" or state["down"]:
        return None
    return max(0, state["nominal"] - state["elapsed"])


def create_observation(context=False):
    if not isinstance(context, bool):
        raise ValueError("context must be true or false")
    combined = create_combined_observation()

    def observe(facts, request):
        result = combined(facts, request)
        rows = result["candidates"]
        if request.group == "machine":
            # Operations of the current attempt already done (position keys).
            for job, row in result["machine_jobs"].items():
                row["done_steps"] = facts.jobs[job]["step"]
        if context and request.group == "machine":
            result["machine_context"] = {
                "wip": len(facts.demands) - len(facts.completed),
                "post_backlog": len(facts.inventory(facts.post[request.owner])),
                "fleet_busy": sum(
                    a["job"] is not None or bool(a["target"]) or bool(a["service"])
                    for a in facts.agvs.values()
                ),
                "downstream": {
                    job: _downstream(facts, job) for job in result["machine_jobs"]
                },
                "terminal": {
                    job: facts.jobs[job]["step"] + 1
                    >= len(facts.demands[facts.jobs[job]["demand"]].steps)
                    for job in result["machine_jobs"]
                },
            }
        if context and request.group == "dispatcher" and request.stage == "delivery":
            for candidate in request.candidates:
                owner = candidate.action[0]
                machine = facts.station.get(owner)
                rows[candidate.identity]["destination_load"] = (
                    len(facts.inventory(owner))
                    + len(facts.commitments(owner))
                    + (facts.machine_state[machine]["status"] != "IDLE")
                    if machine
                    else 0
                )
        if request.group == "dispatcher" and request.stage == "pickup":
            cell = facts.agvs[request.owner]["cell"] if context else None
            for candidate in request.candidates:
                if candidate.action != ("EMPTY_WAIT",):
                    owner = candidate.action[0]
                    row = rows[candidate.identity]
                    row["deliverable_count"] = sum(
                        deliverable(facts, job) for job in facts.ready(owner)
                    )
                    if context:
                        row["ready_in"] = _ready_in(facts, owner)
                        row["travel"] = facts.routes.to_owner(cell, owner)
        elif request.stage == "service" and request.group in ("post", "input"):
            for candidate in request.candidates:
                rows[candidate.identity]["deliverable"] = deliverable(
                    facts, candidate.action[0]
                )
        return result

    return observe


create_observation.OUTPUT_SCHEMA = "smartsom.named-rule-inputs/v1"
