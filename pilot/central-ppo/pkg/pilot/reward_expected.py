"""Pilot reward (outside repo): expected quality cost charged when processing starts.

team = -(overdue_time + quality_penalty * sum_{processing_started} error_rate[mode]) / orders

Realized failures are NOT charged (their expectation was charged at the mode
choice). Per-operation charge p_mode approximates the marginal job-failure cost
(exact marginal is p_mode * prod_{other ops}(1 - p)); evaluation still uses the
official joint cost. Error rates default to the v2 scenario values.
"""

RATES = {"slow": 0.01, "normal": 0.018, "fast": 0.03}


class Reward:
    public_snapshots = False
    requires_events = True
    requires_actions = False

    def __init__(self, *, orders, quality_penalty, rates=None):
        self.orders, self.quality_penalty = orders, quality_penalty
        self.rates = dict(rates or RATES)

    def __call__(self, transition):
        expected = sum(
            self.rates.get(e["mode"], 0.0)
            for e in transition.events
            if e.get("kind") == "processing_started"
        )
        overdue = transition.outcomes["overdue_time"]
        return {"team": -(overdue + self.quality_penalty * expected) / self.orders}

    def begin_episode(self):
        pass

    def get_state(self):
        return {}

    def set_state(self, state):
        if state:
            raise ValueError("stateless reward received state")


def create_reward(*, orders, quality_penalty, rates=None):
    return Reward(orders=orders, quality_penalty=quality_penalty, rates=rates)


create_reward.CONTRACT = "smartsom.reward/v1"
