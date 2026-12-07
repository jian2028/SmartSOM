"""Configurable Dispatcher rules for a strengthened rule baseline (development).

``create_pickup`` is one vehicle-initiated pickup rule with three switches that
can be combined:

``reserved``
    A source counts only with ready jobs that other empty vehicles have not
    already claimed. A vehicle heading for a source and not yet in its pickup
    service claims one load there (one in service is already excluded from
    ``ready``), and
    which load it takes stays the buffer's decision; the rule assumes the claimed
    loads are the source's most urgent ones (least slack) and drops them.
``guard``
    Count only deliverable jobs, as the lookahead Rule does. With nothing
    deliverable anywhere the vehicle goes to the nearest source holding no ready
    job (pre-positioning) before a source whose ready jobs have nowhere to go.
``release_wip``
    CONWIP-like entrance control: the entrance is offered only while the released
    orders in the shop (not completed, not waiting at the entrance) plus empty
    vehicles heading for the entrance and not yet loading there stay below ``release_wip`` times the number
    of machines. While it is open and holds an available order, the entrance
    outranks every other source.

The priority among the remaining sources is ``rule``; ties go to the nearer
source, then the candidate identity. Without any available source the rule
falls back to the nearest offered source (as NR1 does).

``create_delivery`` adds least-loaded and earliest-expected-start destinations
for the loaded vehicle; nearest and the EVR_D vote are the existing V4/V2 rules.
Only public facts of the current decision are read; nothing is reserved.
"""

import math

from smartsom.observations.rule_lookahead import _next_stations, deliverable
from smartsom.representations.v2.facts import view

PICKUP = ("NEAREST", "LWT", "MOQS", "MROQS", "EDD", "SLACK", "DEMD", "MULTI")
DELIVERY = ("LEAST_LOADED", "EARLIEST_START")
# Weights on normalized distance, waiting time, remaining output space and slack
# (each scaled to [0, 1] over the sources, smaller is better after the sign).
WEIGHTS = {
    "balanced": (0.25, 0.25, 0.25, 0.25),
    "distance": (0.5, 0.2, 0.1, 0.2),
    "wait": (0.2, 0.5, 0.1, 0.2),
    "due": (0.2, 0.2, 0.1, 0.5),
}


def _scale(values):
    finite = [v for v in values.values() if math.isfinite(v)]
    low, high = (min(finite), max(finite)) if finite else (0.0, 0.0)
    return {
        k: 1.0
        if not math.isfinite(v)
        else (v - low) / (high - low)
        if high > low
        else 0.0
        for k, v in values.items()
    }


def _out_space(facts, owner):
    """Free places in a machine output buffer; the entrance is unbounded."""
    if facts.roles[owner] != "machine_post":
        return math.inf
    capacity = sum(facts.capacity[owner].values())
    return capacity - len(facts.inventory(owner))


def _feed(facts, job):
    """Load of the emptiest up machine for the job's next operation (DEMD)."""
    stations = _next_stations(facts, job)
    if not stations:
        return math.inf

    def load(pre):
        holds = facts.machine_state[facts.station[pre]]["job"] is not None
        return len(facts.inventory(pre)) + len(facts.commitments(pre)) + holds

    return min(load(pre) for pre in stations)


def _scores(rule, facts, rows, distance, weights):
    """Smaller is better; ``rows`` maps a source to its available jobs."""
    v = view(facts)
    if rule == "NEAREST":
        return dict(distance)
    if rule == "LWT":
        return {o: -max(v.job(j)[2] for j in jobs) for o, jobs in rows.items()}
    if rule == "MOQS":
        return {o: -len(jobs) for o, jobs in rows.items()}
    if rule == "MROQS":
        return {o: _out_space(facts, o) for o in rows}
    if rule == "EDD":
        return {o: min(v.job(j)[0] for j in jobs) for o, jobs in rows.items()}
    if rule == "SLACK":
        return {
            o: min(v.job(j)[0] - v.job(j)[1] for j in jobs) for o, jobs in rows.items()
        }
    if rule == "DEMD":
        return {o: min(_feed(facts, j) for j in jobs) for o, jobs in rows.items()}
    near = _scale(distance)
    wait = _scale({o: -max(v.job(j)[2] for j in jobs) for o, jobs in rows.items()})
    space = _scale({o: _out_space(facts, o) for o in rows})
    slack = _scale(
        {o: min(v.job(j)[0] - v.job(j)[1] for j in jobs) for o, jobs in rows.items()}
    )
    a, b, c, d = weights
    return {o: a * near[o] + b * wait[o] + c * space[o] + d * slack[o] for o in rows}


def _claims(facts, owner, vehicle):
    """Other empty vehicles heading for ``owner`` and not yet bound to a job.

    A vehicle already in its pickup service is excluded: ``ready`` no longer
    lists the job it is loading.
    """
    return sum(
        v != vehicle
        and facts.agvs[v]["job"] is None
        and facts.agvs[v]["service"] is None
        for v in facts.commitments(owner)
    )


def create_pickup(
    *, rule="NEAREST", reserved=False, guard=False, release_wip=None, weights="balanced"
):
    if rule not in PICKUP:
        raise ValueError(f"unknown pickup rule: {rule}")
    if not isinstance(reserved, bool) or not isinstance(guard, bool):
        raise ValueError("reserved and guard must be true or false")
    if release_wip is not None and not (
        isinstance(release_wip, (int, float)) and release_wip > 0
    ):
        raise ValueError("release_wip must be a positive number or null")
    if weights not in WEIGHTS:
        raise ValueError(f"unknown weight preset: {weights}")
    preset = WEIGHTS[weights]

    def choose(facts, request, candidates):
        if (request.group, request.stage) != ("dispatcher", "pickup"):
            raise ValueError("pickup rules are Dispatcher pickup rules")
        if not candidates:
            return None
        cell = facts.agvs[request.owner]["cell"]
        distance = {
            c.action[0]: facts.routes.to_owner(cell, c.action[0]) for c in candidates
        }
        v = view(facts)
        closed, rows, held = set(), {}, set()
        for candidate in candidates:
            owner = candidate.action[0]
            jobs = list(facts.ready(owner))
            if jobs:
                held.add(owner)
            if facts.roles[owner] == "system_input" and release_wip is not None:
                shop = (
                    len(facts.demands)
                    - len(facts.completed)
                    - len(facts.inventory(owner))
                )
                if shop + _claims(facts, owner, request.owner) >= release_wip * len(
                    facts.machines
                ):
                    closed.add(owner)
                    continue
            if guard:
                jobs = [j for j in jobs if deliverable(facts, j)]
            if reserved:
                taken = _claims(facts, owner, request.owner)
                if taken:
                    jobs = sorted(jobs, key=lambda j: (v.job(j)[0] - v.job(j)[1], j))
                    jobs = jobs[taken:]
            if jobs:
                rows[owner] = jobs
        if not rows:
            pool = [c for c in candidates if c.action[0] not in closed] or list(
                candidates
            )
            if guard:
                empty = [c for c in pool if c.action[0] not in held]
                pool = empty or pool
            return min(pool, key=lambda c: (distance[c.action[0]], c.identity)).identity
        pool = [c for c in candidates if c.action[0] in rows]
        if release_wip is not None:
            entrance = [c for c in pool if facts.roles[c.action[0]] == "system_input"]
            if entrance:
                return min(
                    entrance, key=lambda c: (distance[c.action[0]], c.identity)
                ).identity
        scores = _scores(rule, facts, rows, {o: distance[o] for o in rows}, preset)
        return min(
            pool,
            key=lambda c: (scores[c.action[0]], distance[c.action[0]], c.identity),
        ).identity

    return choose


create_pickup.CONTRACT = "smartsom.rule/v1"


def create_delivery(*, rule):
    """LEAST_LOADED: fewest jobs in the PRE buffer plus vehicles heading there plus
    one while the machine is not idle (the pS-rS-sL ``least_loaded`` measure).
    EARLIEST_START: travel plus the nominal work queued in the PRE buffer plus
    the remaining nominal work of the job on the machine. The exit scores 0;
    ties go to the nearer destination, then the identity."""
    if rule not in DELIVERY:
        raise ValueError(f"unknown delivery rule: {rule}")

    def choose(facts, request, candidates):
        if (request.group, request.stage) != ("dispatcher", "delivery"):
            raise ValueError("delivery rules are Dispatcher delivery rules")
        if not candidates:
            return None
        cell = facts.agvs[request.owner]["cell"]
        v = view(facts)

        def key(candidate):
            owner = candidate.action[0]
            distance = facts.routes.to_owner(cell, owner)
            machine = facts.station.get(owner)
            if machine is None:
                return (0, distance, candidate.identity)
            state = facts.machine_state[machine]
            if rule == "LEAST_LOADED":
                load = (
                    len(facts.inventory(owner))
                    + len(facts.commitments(owner))
                    + (state["status"] != "IDLE")
                )
            else:
                running = (
                    max(0, state["nominal"] - state["elapsed"])
                    if state["status"] == "PROCESSING"
                    else 0
                )
                load = distance + v.pre_work(machine) + running
            return (load, distance, candidate.identity)

        return min(candidates, key=key).identity

    return choose


create_delivery.CONTRACT = "smartsom.rule/v1"
