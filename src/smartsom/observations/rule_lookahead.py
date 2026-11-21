"""Combined Rule inputs plus whether a job, once picked up, has somewhere to go.

A job is deliverable when it is finished (the exit always accepts) or when some
machine that is up, can do its next operation and still has station room would
take it. Room is the public station quota less the loads that are riding on a
vehicle without a destination or are being loaded right now: those were picked
up for the same machines and will claim the room first. Such a load is counted
against every machine that could take it, which errs towards waiting. Only
public facts of the current decision are read, and nothing is reserved: a job
that is deliverable now can lose its room before the vehicle arrives.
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


def _deliverable(facts):
    cache = facts.component_cache.setdefault("rule_lookahead", {})
    if "floating" not in cache:
        floating = Counter()
        for vehicle in facts.agvs:
            row = facts.agvs[vehicle]
            service = row["service"]
            if row["job"] and row["target"] is None:
                job = row["job"]
            elif service and service["kind"] == "pickup":
                # Not ready any more and not yet on the vehicle.
                job = service["job"]
            else:
                continue
            floating.update(_next_stations(facts, job) or ())
        cache["floating"] = floating
        cache["room"] = {}
    floating = cache["floating"]
    rooms = cache["room"]

    def room(pre):
        if pre not in rooms:
            rooms[pre] = facts.quota(pre) - floating[pre]
        return rooms[pre]

    def deliverable(job):
        if job not in cache:
            stations = _next_stations(facts, job)
            cache[job] = stations is None or any(room(pre) > 0 for pre in stations)
        return cache[job]

    return deliverable


def create_observation():
    combined = create_combined_observation()

    def observe(facts, request):
        result = combined(facts, request)
        rows = result["candidates"]
        if request.group == "dispatcher" and request.stage == "pickup":
            deliverable = _deliverable(facts)
            for candidate in request.candidates:
                if candidate.action != ("EMPTY_WAIT",):
                    rows[candidate.identity]["deliverable_count"] = sum(
                        map(deliverable, facts.ready(candidate.action[0]))
                    )
        elif request.stage == "service" and request.group in ("post", "input"):
            deliverable = _deliverable(facts)
            for candidate in request.candidates:
                rows[candidate.identity]["deliverable"] = deliverable(
                    candidate.action[0]
                )
        return result

    return observe


create_observation.OUTPUT_SCHEMA = "smartsom.named-rule-inputs/v1"
