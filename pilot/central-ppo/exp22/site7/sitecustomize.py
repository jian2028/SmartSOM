"""Pilot exp22 (outside repo): exp19 hooks (site5) + eager ISL-C input layers.

Parallel training sampling (num_envs > 1) ships the policy weights to worker processes
before any forward pass, which fails on the ISL-C LazyLinear layers (uninitialized
parameters). PILOT_GLOBAL_WIDTH=W replaces context[0] and critic[0] with nn.Linear(W, 64)
(same default initialization family as a materialized LazyLinear). W = 1210 on the small map.
"""
import os
_site5 = os.environ["PILOT_SITE5"]
exec(compile(open(_site5).read(), _site5, "exec"), {"__name__": "pilot_site5", "__file__": _site5})
_w = int(os.environ.get("PILOT_GLOBAL_WIDTH", "0"))
if _w:
    from torch import nn
    import pilot.islc as _islc
    _init = _islc.Network.__init__

    def _eager_init(self, *a, **kw):
        _init(self, *a, **kw)
        self.context[0] = nn.Linear(_w, 64)
        if hasattr(self, "critic"):
            self.critic[0] = nn.Linear(_w, 64)

    _islc.Network.__init__ = _eager_init
