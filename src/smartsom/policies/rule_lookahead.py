"""Combined Rule that does not pick up a job with nowhere to go.

The combined Rule sends an empty vehicle to the nearest source with ready jobs.
When one machine is full, every vehicle can end up holding a job for it while
nobody is left to empty its output buffer, and the shop locks. Here a vehicle
prefers a source that holds a deliverable job, still pre-positions at a source
with nothing ready yet, and waits rather than load from a source whose ready
jobs are all undeliverable. On site it loads a deliverable job first. Every
other decision is the combined Rule's.

With ``mode`` the machines keep the Rule's job and process it in that mode
wherever it is offered, instead of the mode the Rule derives from the due date.
With ``mode_rule`` they keep the job and take the mode from tunable thresholds:
fast when the time to due is below ``fast_cr`` times the remaining work or the
machine has at least ``fast_queue`` jobs to choose from, else normal below
``normal_cr`` or from ``normal_queue`` jobs, else slow (normal when ``slow`` is
off). The Rule's own choice is ``fast_cr`` 1 and ``normal_cr`` 1.2, no queues.

Optional keys that read other agents (development; all off by default): fast
when ``downstream_starved`` and the job's next machine is idle with nothing in or
heading for its PRE buffer, or when at least ``wip_fast`` orders are in the
system. The mode is capped at normal (slow stays slow when the due-based rule
gives slow) when the next machine's PRE occupancy plus inbound loads reach its
capacity less ``downstream_full``, or when this machine's POST buffer holds at
least ``post_backlog`` jobs. A cap overrides every fast trigger. With
``fleet_busy`` N, when at least N vehicles are not idle the fast triggers are
off and the rule gives the mode it would give without them.

Position keys (development; all off by default) read ``done_steps``, the
operations of the job's current attempt already completed (after an inline
scrap the new attempt starts at 0): with ``slow_from`` N the mode is slow when
done_steps >= N and, if ``slow_max_queue`` Q is set, at most Q other jobs wait
at the machine; this overrides every other trigger except the caps. With
``no_fast_from`` N every fast trigger is off when done_steps >= N. With
``fast_until`` N fast is a trigger while done_steps < N.

With ``anticipate`` a vehicle with no source holding a deliverable job picks,
among sources with nothing ready, the one whose machine finishes soonest
relative to the travel time (least expected wait on arrival, then distance)
instead of the nearest one.

Information-value options (development; all off by default): ``pickup``
"nearest" uses the combined Rule's pickup and loading (nearest source with a
ready job, no destination check). ``delivery`` "nearest" sends a loaded vehicle
to the nearest offered destination; "least_loaded" to the one with the fewest
jobs in its PRE buffer plus vehicles heading there plus one if its machine is
not idle (needs the observation's ``context``), ties by distance. ``sequence``
"downstream" starts, among the machine's jobs, one whose next machine has PRE
room, then one whose next machine is starved, then the least loaded next
machine, then the earliest due date (needs ``context``). ``sequence`` "EDD",
"MDD", "CR" or "SLACK" (the Stage 3 machine menu) starts the job with the
smallest due date, max(due, remaining work), due/remaining work or due less
remaining work (time to due and public nominal work), ties by the job's normal
time then identity; the mode is chosen as without ``sequence``. "EDD" is the
Rule's own order.
"""

import math

from smartsom.policies.rule_combined import BaseRule as CombinedRule

MODE_RULE = {
    "fast_cr": 1.0,
    "normal_cr": 1.2,
    "fast_queue": None,
    "normal_queue": None,
    "slow": True,
    "downstream_full": None,
    "downstream_starved": False,
    "post_backlog": None,
    "wip_fast": None,
    "fleet_busy": None,
    "fast_until": None,
    "no_fast_from": None,
    "slow_from": None,
    "slow_max_queue": None,
}

EXTENDED = (
    "downstream_full",
    "downstream_starved",
    "post_backlog",
    "wip_fast",
    "fleet_busy",
)


SEQUENCE = {
    "EDD": lambda due, work: due,
    "MDD": lambda due, work: max(due, work),
    "CR": lambda due, work: due / work if work > 0 else math.inf,
    "SLACK": lambda due, work: due - work,
}


class LookaheadRule(CombinedRule):
    def __init__(
        self,
        method="rule",
        seed=0,
        mode=None,
        mode_rule=None,
        anticipate=False,
        pickup="lookahead",
        delivery=None,
        sequence=None,
    ):
        super().__init__(method, seed)
        self.pickup, self.delivery, self.sequence = pickup, delivery, sequence
        self.mode = mode
        self.mode_rule = None if mode_rule is None else {**MODE_RULE, **mode_rule}
        self.anticipate = anticipate
        # Read the other agents' facts only when a key that uses them is set.
        self._extended = self.mode_rule is not None and any(
            self.mode_rule[k] not in (None, False) for k in EXTENDED
        )

    def _mode(self, jobs, job, context=None):
        rule = self.mode_rule
        due, work = jobs[job]["due_ticks"], jobs[job]["remaining_normal_ticks"]
        queue = len(jobs)
        done = jobs[job].get("done_steps")
        no_fast = (
            context is not None
            and rule["fleet_busy"] is not None
            and context["fleet_busy"] >= rule["fleet_busy"]
        ) or (rule["no_fast_from"] is not None and done >= rule["no_fast_from"])
        if context is not None:
            down = context["downstream"][job]
            capped = (
                rule["downstream_full"] is not None
                and down is not None
                and down["load"] >= down["capacity"] - rule["downstream_full"]
            ) or (
                rule["post_backlog"] is not None
                and context["post_backlog"] >= rule["post_backlog"]
            )
            if capped:
                if not rule["slow"] or due < rule["normal_cr"] * work:
                    return "normal"
                return "slow"
            if not no_fast and (
                (rule["downstream_starved"] and down is not None and down["starved"])
                or (context["wip"] >= (rule["wip_fast"] or math.inf))
            ):
                return "fast"
        if (
            rule["slow_from"] is not None
            and done >= rule["slow_from"]
            and queue - 1
            <= (math.inf if rule["slow_max_queue"] is None else rule["slow_max_queue"])
        ):
            return "slow"
        if not no_fast and (
            due < rule["fast_cr"] * work
            or queue >= (rule["fast_queue"] or math.inf)
            or (rule["fast_until"] is not None and done < rule["fast_until"])
        ):
            return "fast"
        if (
            due < rule["normal_cr"] * work
            or queue >= (rule["normal_queue"] or math.inf)
            or not rule["slow"]
        ):
            return "normal"
        return "slow"

    @staticmethod
    def _downstream_job(request):
        jobs = request.inputs["machine_jobs"]
        context = request.inputs["machine_context"]

        def key(job):
            down = context["downstream"][job]
            if context["terminal"][job]:
                room, starved, load = True, False, 0
            elif down is None:
                room, starved, load = False, False, math.inf
            else:
                room = down["load"] < down["capacity"]
                starved, load = down["starved"], down["load"]
            row = jobs[job]
            return (
                not room,
                not starved,
                load,
                row["due_ticks"],
                row["normal_ticks"],
                job,
            )

        return min(jobs, key=key)

    def _sequenced(self, request):
        jobs = request.inputs["machine_jobs"]
        order = SEQUENCE[self.sequence]
        job = min(
            jobs,
            key=lambda j: (
                order(jobs[j]["due_ticks"], jobs[j]["remaining_normal_ticks"]),
                jobs[j]["normal_ticks"],
                j,
            ),
        )
        if self.mode or self.mode_rule is not None:
            mode = self.mode or self._mode(
                jobs,
                job,
                request.inputs.get("machine_context") if self._extended else None,
            )
            if any(c.action == (job, mode) for c in request.candidates):
                return (job, mode)
        # As the combined Rule: the critical-ratio mode, else normal, else fastest.
        due, work = jobs[job]["due_ticks"], jobs[job]["remaining_normal_ticks"]
        mode = "fast" if due < work else "normal" if 5 * due < 6 * work else "slow"
        values = request.inputs["candidates"]
        return min(
            (c for c in request.candidates if c.action[0] == job),
            key=lambda c: (
                c.action[1] != mode,
                c.action[1] != "normal",
                values[c.identity]["nominal_duration"],
                c.identity,
            ),
        ).action

    def choose(self, request, critic=None):
        if request.group == "machine" and self.sequence in SEQUENCE:
            return self._sequenced(request)
        if request.group == "machine" and self.sequence == "downstream":
            job = self._downstream_job(request)
            if self.mode or self.mode_rule is not None:
                mode = self.mode or self._mode(
                    request.inputs["machine_jobs"],
                    job,
                    request.inputs.get("machine_context") if self._extended else None,
                )
                if any(c.action == (job, mode) for c in request.candidates):
                    return (job, mode)
            values = request.inputs["candidates"]
            return min(
                (c for c in request.candidates if c.action[0] == job),
                key=lambda c: (
                    c.action[1] != "normal",
                    values[c.identity]["nominal_duration"],
                    c.identity,
                ),
            ).action
        if request.group == "dispatcher" and request.stage == "delivery":
            values = request.inputs["candidates"]
            if self.delivery == "nearest":
                return min(
                    request.candidates,
                    key=lambda c: (values[c.identity]["distance"], c.identity),
                ).action
            if self.delivery == "least_loaded":
                return min(
                    request.candidates,
                    key=lambda c: (
                        values[c.identity]["destination_load"],
                        values[c.identity]["distance"],
                        c.identity,
                    ),
                ).action
        if self.pickup == "nearest" and (
            (request.group == "dispatcher" and request.stage == "pickup")
            or (request.stage == "service" and request.group in ("post", "input"))
        ):
            return CombinedRule.choose(self, request, critic)
        if request.group == "machine" and (self.mode or self.mode_rule is not None):
            job = super().choose(request, critic)[0]
            mode = self.mode or self._mode(
                request.inputs["machine_jobs"],
                job,
                request.inputs.get("machine_context") if self._extended else None,
            )
            if any(c.action == (job, mode) for c in request.candidates):
                return (job, mode)
        values = request.inputs["candidates"]
        if request.group == "dispatcher" and request.stage == "pickup":
            wait = [c for c in request.candidates if c.action == ("EMPTY_WAIT",)]
            sources = [c for c in request.candidates if c.action != ("EMPTY_WAIT",)]

            def tier(candidate):
                row = values[candidate.identity]
                if row["deliverable_count"]:
                    return 0
                return 1 if row["ready_count"] == 0 else 2

            selected = min(
                sources,
                key=lambda c: (
                    tier(c),
                    values[c.identity]["distance"],
                    values[c.identity]["ready_min_due"],
                    c.identity,
                ),
            )
            if tier(selected) == 2 and wait:
                return wait[0].action
            if self.anticipate and tier(selected) == 1:

                def expected_wait(candidate):
                    row = values[candidate.identity]
                    if row["ready_in"] is None:
                        return (1, 0)
                    return (0, max(0, row["ready_in"] - row["travel"]))

                selected = min(
                    (c for c in sources if tier(c) == 1),
                    key=lambda c: (
                        expected_wait(c),
                        values[c.identity]["travel"],
                        values[c.identity]["ready_min_due"],
                        c.identity,
                    ),
                )
            return selected.action
        if request.stage == "service" and request.group in ("post", "input"):
            return min(
                request.candidates,
                key=lambda c: (
                    not values[c.identity]["deliverable"],
                    values[c.identity]["due_slack"],
                    c.identity,
                ),
            ).action
        return super().choose(request, critic)


def create_policy(
    *,
    seed=0,
    control="base",
    mode=None,
    mode_rule=None,
    anticipate=False,
    pickup="lookahead",
    delivery=None,
    sequence=None,
):
    if control != "base":
        raise ValueError("the lookahead Rule supports distributed control only")
    if mode not in (None, "slow", "normal", "fast"):
        raise ValueError(f"unknown processing mode: {mode}")
    if mode_rule is not None and (mode or set(mode_rule) - set(MODE_RULE)):
        raise ValueError("mode_rule takes the MODE_RULE keys and excludes mode")
    if not isinstance(anticipate, bool):
        raise ValueError("anticipate must be true or false")
    if pickup not in ("lookahead", "nearest"):
        raise ValueError(f"unknown pickup rule: {pickup}")
    if delivery not in (None, "nearest", "least_loaded"):
        raise ValueError(f"unknown delivery rule: {delivery}")
    if sequence not in (None, "downstream", *SEQUENCE):
        raise ValueError(f"unknown sequencing rule: {sequence}")
    return LookaheadRule(
        "rule", seed, mode, mode_rule, anticipate, pickup, delivery, sequence
    )


create_policy.CONTRACT = "smartsom.policy/v1"
