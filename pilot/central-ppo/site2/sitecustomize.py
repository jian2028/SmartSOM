"""Pilot v2 site hooks (outside repo). LOG deadlock/episode logger from tools/site,
plus the rule-teacher patch when PILOT_TEACHER is set."""
import os, sys
_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.dirname(_here)
_old = os.path.join(_root, "tools", "site", "sitecustomize.py")
if os.environ.get("SMARTSOM_PILOT") and os.path.exists(_old):
    exec(compile(open(_old).read(), _old, "exec"), {"__name__": "pilot_site_v1"})
if os.environ.get("PILOT_TEACHER"):
    sys.path.insert(0, os.path.join(_root, "pkg"))
    import pilot.teacher_patch  # noqa: F401
if os.environ.get("PILOT_EXPECTED_QUALITY"):
    # Expected quality cost charged at processing start (see pkg/pilot/reward_expected.py).
    import smartsom.rewards.default as _rd
    _RATES = {"slow": 0.01, "normal": 0.018, "fast": 0.03}
    _rd.Reward.requires_events = True

    def _expected_reward(self, transition):
        expected = sum(_RATES.get(e["mode"], 0.0) for e in transition.events
                       if e.get("kind") == "processing_started")
        return {"team": -(transition.outcomes["overdue_time"]
                          + self.quality_penalty * expected) / self.orders}
    _rd.Reward.__call__ = _expected_reward
if os.environ.get("PILOT_ISLC"):
    # Register the pilot ISL-C module under the smartsom namespace (resolver only
    # loads smartsom.* targets; parallel evaluation requires target components).
    if os.path.join(_root, "pkg") not in sys.path:
        sys.path.insert(0, os.path.join(_root, "pkg"))
    import importlib as _il
    sys.modules["smartsom.pilot_islc"] = _il.import_module("pilot.islc")
if os.environ.get("PILOT_SHAPING_C"):
    # Potential-based shaping on top of the (expected-quality) default reward; see pkg/pilot/shaping.py.
    import smartsom.rewards.default as _rd2
    from pilot import shaping as _sh
    _base_call, _base_begin = _rd2.Reward.__call__, _rd2.Reward.begin_episode

    def _shaped(self, transition):
        out = _base_call(self, transition)
        value = _sh.phi(self.orders, transition.end)
        prev = getattr(self, "_phi_prev", None)
        self._phi_prev = value
        if value is not None and prev is not None:
            out = dict(out)
            out["team"] += value - prev
            _sh.STATS["total"] += value - prev
        return out

    def _begin(self):
        self._phi_prev = None
        _base_begin(self)
    _rd2.Reward.__call__, _rd2.Reward.begin_episode = _shaped, _begin
