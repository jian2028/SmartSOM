"""V4 dispatcher menu rules.

LOOKAHEAD sends the vehicle where the lookahead Rule would send it among the same
ordinary candidates. Waiting empty is not part of the rule: where the decision
protocol offers it, it stays a separate action, and a dispatcher fixed on this
rule then differs from the Rule, which can wait.

The pickup rules of ``create_pickup`` share the lookahead Rule's condition and
differ only in priority. While some source holds a deliverable ready job, each
of them chooses among those sources; otherwise each returns LOOKAHEAD's choice.
LOOKAHEAD itself takes the nearest such source, so the menu is nearest, DUE,
FEED and CLEAR, with MIX as a fixed-weight reference. The dispatcher names a
source only: which job is loaded there stays the buffer's decision.
"""

import math
from dataclasses import replace

from smartsom.observations.rule_lookahead import (
    create_observation,
    deliverable,
    open_stations,
)
from smartsom.policies.rule_lookahead import LookaheadRule
from smartsom.representations.v2.facts import view

PICKUP = ("DUE", "FEED", "CLEAR", "MIX")


def create_lookahead():
    observe = create_observation()
    rule = LookaheadRule()

    def choose(facts, request, candidates):
        if request.group != "dispatcher":
            raise ValueError("V4 LOOKAHEAD is a Dispatcher rule")
        if not candidates:
            return None
        scoped = replace(request, candidates=tuple(candidates))
        action = rule.choose(replace(scoped, inputs=observe(facts, scoped)))
        return next(c.identity for c in candidates if c.action == action)

    return choose


create_lookahead.CONTRACT = "smartsom.rule/v1"


def _scale(values):
    low, high = min(values.values()), max(values.values())
    return {
        k: (v - low) / (high - low) if high > low else 0.0 for k, v in values.items()
    }


def _pickup_scores(rule, facts, rows, distance):
    """Smaller is better. ``rows`` maps a source to its deliverable ready jobs."""
    v = view(facts)
    if rule == "DUE":
        # The least slack (time to due less remaining work) among those jobs.
        return {
            owner: min(v.job(j)[0] - v.job(j)[1] for j in jobs)
            for owner, jobs in rows.items()
        }
    if rule == "FEED":
        # The emptiest machine one of those jobs could go to: jobs in its PRE
        # buffer, loads on their way to it, and the job it holds. A finished job
        # feeds no machine.
        def load(pre):
            holds = facts.machine_state[facts.station[pre]]["job"] is not None
            return len(facts.inventory(pre)) + len(facts.commitments(pre)) + holds

        return {
            owner: min(
                (load(pre) for j in jobs for pre in open_stations(facts, j) or ()),
                default=math.inf,
            )
            for owner, jobs in rows.items()
        }
    if rule == "CLEAR":
        # A blocked machine's output first, then the fullest output buffer; the
        # entry buffer comes last.
        def fill(owner):
            if facts.roles[owner] != "machine_post":
                return (True, 0.0)
            blocked = facts.machine_state[facts.station[owner]]["status"] == "BLOCKED"
            return (not blocked, -v.occupancy(owner))

        return {owner: fill(owner) for owner in rows}
    # MIX: equal weights on distance and net stock (vehicles on their way less
    # loads waiting), each scaled to [0, 1] over the sources.
    stock = {
        owner: len(facts.commitments(owner)) - len(jobs) for owner, jobs in rows.items()
    }
    near, need = _scale(distance), _scale(stock)
    return {owner: 0.5 * near[owner] + 0.5 * need[owner] for owner in rows}


def create_pickup(*, rule):
    if rule not in PICKUP:
        raise ValueError(f"unknown V4 pickup rule: {rule}")
    lookahead = create_lookahead()

    def choose(facts, request, candidates):
        if (request.group, request.stage) != ("dispatcher", "pickup"):
            raise ValueError("V4 pickup rules are Dispatcher pickup rules")
        rows = {}
        for candidate in candidates:
            owner = candidate.action[0]
            jobs = [j for j in facts.ready(owner) if deliverable(facts, j)]
            if jobs:
                rows[owner] = jobs
        if not rows:
            return lookahead(facts, request, candidates)
        cell = facts.agvs[request.owner]["cell"]
        distance = {owner: facts.routes.to_owner(cell, owner) for owner in rows}
        scores = _pickup_scores(rule, facts, rows, distance)
        return min(
            (c for c in candidates if c.action[0] in rows),
            key=lambda c: (scores[c.action[0]], distance[c.action[0]], c.identity),
        ).identity

    return choose


create_pickup.CONTRACT = "smartsom.rule/v1"


def create_nearest(*, rank=1):
    """Local Dispatcher rule: the ``rank``-th nearest offered owner.

    At pickup only sources holding a ready load count (the nearest source when
    none holds one); at delivery every offered destination counts. With fewer
    such owners than ``rank`` the farthest of them is chosen. Distance is the
    vehicle's own route length; no machine or buffer state is read.
    """
    if not isinstance(rank, int) or rank < 1:
        raise ValueError("rank must be a positive integer")

    def choose(facts, request, candidates):
        if request.group != "dispatcher":
            raise ValueError("V4 nearest rules are Dispatcher rules")
        if not candidates:
            return None
        cell = facts.agvs[request.owner]["cell"]
        pool = list(candidates)
        if request.stage == "pickup":
            ready = [c for c in pool if facts.ready(c.action[0])]
            if not ready:
                rank_, pool = 1, pool
            else:
                rank_, pool = rank, ready
        else:
            rank_ = rank
        pool.sort(key=lambda c: (facts.routes.to_owner(cell, c.action[0]), c.identity))
        return pool[min(rank_, len(pool)) - 1].identity

    return choose


create_nearest.CONTRACT = "smartsom.rule/v1"
