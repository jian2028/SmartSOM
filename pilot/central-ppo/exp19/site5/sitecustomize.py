"""Pilot exp19 (outside repo): advantage normalization over actor (sampled) rows only.

The PPO update (repo BasePPO.update and its pilot copy pilot.teacher_patch._update, which
is the one actually installed in exp11-18) normalizes raw advantages with the mean/std of
ALL records of a group, including single-candidate (deterministic, actor_mask False)
records, while the actor loss uses only actor_mask rows. The advdiag replay (12/6) showed
every sampled kind then carries a common offset of about +1 std (normalized advantage
~0.95-1.2, kind differences ~0.05): a noise term that dominates the policy gradient.
PILOT_ACTOR_NORM=1 computes the mean/std over actor_mask rows only (per-decision
normalization). Applied AFTER site2 to whichever update function is installed.
Optional PILOT_ADV_STATS logs advantage-by-kind (read-only, advstats.py).
"""
import inspect, os, sys, textwrap
_site2 = os.environ["PILOT_SITE2"]
exec(compile(open(_site2).read(), _site2, "exec"), {"__name__": "pilot_site2", "__file__": _site2})
if os.environ.get("PILOT_ACTOR_NORM") == "1":
    import smartsom.learning.ppo.learner as _L
    _fn = _L.BasePPO.update
    _mod = sys.modules[_fn.__module__]
    _src = textwrap.dedent(inspect.getsource(_fn))
    _lines = _src.splitlines(keepends=True)
    _i = next(i for i, l in enumerate(_lines) if 'advantages = torch.tensor([r["raw_advantage"] for r in rows])' in l)
    _j = next(j for j in range(_i + 1, _i + 6) if ".clamp(min=1e-6)" in _lines[j])
    if not all("advantages" in l or "unbiased" in l or "clamp" in l for l in _lines[_i:_j + 1]):
        raise RuntimeError("PILOT_ACTOR_NORM: unexpected normalization block")
    _pad = _lines[_i][: len(_lines[_i]) - len(_lines[_i].lstrip())]
    _new = [
        _pad + 'advantages = torch.tensor([r["raw_advantage"] for r in rows])\n',
        _pad + '_actor = torch.tensor([bool(r["actor_mask"]) for r in rows])\n',
        _pad + '_ref = advantages[_actor] if bool(_actor.any()) else advantages\n',
        _pad + 'advantages = (advantages - _ref.mean()) / _ref.std(unbiased=False).clamp(min=1e-6)\n',
    ]
    _patched = "".join(_lines[:_i] + _new + _lines[_j + 1:])
    if sum('"raw_advantage"' in l for l in _lines) != 1:
        raise RuntimeError("PILOT_ACTOR_NORM: raw_advantage used more than once")
    _ns = {}
    exec(compile(_patched, _mod.__file__, "exec"), _mod.__dict__, _ns)
    _new_fn = _ns[_fn.__name__]
    _new_fn.__qualname__ = _fn.__qualname__
    _L.BasePPO.update = _new_fn
    _L._PILOT_ACTOR_NORM = (_fn.__module__, _fn.__name__)
if os.environ.get("PILOT_ADV_STATS"):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import advstats  # noqa: F401
