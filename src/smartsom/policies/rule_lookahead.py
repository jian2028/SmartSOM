"""Combined Rule that does not pick up a job with nowhere to go.

The combined Rule sends an empty vehicle to the nearest source with ready jobs.
When one machine is full, every vehicle can end up holding a job for it while
nobody is left to empty its output buffer, and the shop locks. Here a vehicle
prefers a source that holds a deliverable job, still pre-positions at a source
with nothing ready yet, and waits rather than load from a source whose ready
jobs are all undeliverable. On site it loads a deliverable job first. Every
other decision is the combined Rule's.
"""

from smartsom.policies.rule_combined import BaseRule as CombinedRule


class LookaheadRule(CombinedRule):
    def choose(self, request, critic=None):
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


def create_policy(*, seed=0, control="base"):
    if control != "base":
        raise ValueError("the lookahead Rule supports distributed control only")
    return LookaheadRule("rule", seed)


create_policy.CONTRACT = "smartsom.policy/v1"
