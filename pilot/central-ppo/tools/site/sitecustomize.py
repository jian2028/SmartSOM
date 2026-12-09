"""Overnight pilot patches (outside the repo). Active only when SMARTSOM_PILOT is set.

SMARTSOM_PILOT=A0  -> CONWIP removed; deadlock detector logs only.
SMARTSOM_PILOT=A1  -> CONWIP removed; one-time penalty when a deadlock is detected
                      (Hu et al. 2020 JMS style penalty; simulation continues).
SMARTSOM_PILOT=LOG -> detector logs only, CONWIP untouched (validation).
Env: SMARTSOM_PILOT_W (stall window ticks, default 1000),
     SMARTSOM_PILOT_P (penalty in reward units, default 10000),
     SMARTSOM_PILOT_LOG (directory for jsonl logs).
"""
import os

MODE = os.environ.get("SMARTSOM_PILOT")
if MODE:
    import json, time
    W = int(os.environ.get("SMARTSOM_PILOT_W", "1000"))
    P = float(os.environ.get("SMARTSOM_PILOT_P", "10000"))
    LOGDIR = os.environ.get("SMARTSOM_PILOT_LOG")
    PENDING = {"penalty": 0.0}

    def _log(kind, row):
        if not LOGDIR:
            return
        os.makedirs(LOGDIR, exist_ok=True)
        with open(os.path.join(LOGDIR, f"{kind}-{os.getpid()}.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")

    from smartsom.engine import central_control as _cc
    from smartsom.engine.production import ProductionSimulator as _PS
    import smartsom.rewards.default as _rd

    if MODE in ("A0", "A1"):
        _init = _cc.CentralControl.__init__

        def _cc_init(self, core, settings=None):
            _init(self, core, settings)
            self.wip_limit = None
        _cc.CentralControl.__init__ = _cc_init

    def _released(sim):
        return sum(1 for j in sim.jobs.values() if j["location"] != "queue"
                   and sim.roles.get(j["location"]) not in ("system_input", "system_output"))

    _boundary = _PS._boundary

    def _pilot_boundary(self):
        _boundary(self)
        st = self.__dict__.setdefault("_pilot", None)
        if st is None:
            st = self._pilot = {"last": self.tick, "prog": -1, "gap": 0,
                                "flag": None, "ended": False}
        prog = sum(j["step"] for j in self.jobs.values()) + len(self.completed)
        if prog != st["prog"]:
            st["prog"], st["last"] = prog, self.tick
        gap = self.tick - st["last"]
        st["gap"] = max(st["gap"], gap)
        if st["flag"] is None and gap >= W and _released(self) > 0:
            st["flag"] = self.tick
            if MODE == "A1":
                PENDING["penalty"] += P
            _log("deadlock", {"t": time.time(), "tick": self.tick, "wip": _released(self),
                              "completed": len(self.completed), "total": len(self.demands),
                              "seed": getattr(self.scenario, "seed", None)})
        if self.done and not st["ended"]:
            st["ended"] = True
            _log("episode", {"t": time.time(), "tick": self.tick, "max_gap": st["gap"],
                             "deadlock_tick": st["flag"], "completed": len(self.completed),
                             "total": len(self.demands), "status": self.status,
                             "seed": getattr(self.scenario, "seed", None)})
    _PS._boundary = _pilot_boundary

    if MODE == "A1":
        _call = _rd.Reward.__call__

        def _reward(self, transition):
            out = _call(self, transition)
            if PENDING["penalty"]:
                out = dict(out)
                out["team"] = out["team"] - PENDING["penalty"]
                PENDING["penalty"] = 0.0
            return out
        _rd.Reward.__call__ = _reward

    INIT = os.environ.get("SMARTSOM_PILOT_INIT")
    if INIT:
        import smartsom.algorithms.base_policy as _bp
        _build = _bp.build_policy

        def _pilot_build(*args, **kwargs):
            policy = _build(*args, **kwargs)
            if kwargs.get("training", True):
                policy.load(INIT)
                _log("init", {"t": time.time(), "init": INIT})
            return policy
        _bp.build_policy = _pilot_build

# --- Experiment 4 (C group): Direct Workload Control style release (pilot adaptation) ---
# SMARTSOM_RELEASE_N=N : a transport task that picks a job up from system_input is offered
# only when the destination station's direct load (items at the station + vehicles
# committed to it = station capacity - quota) is below N. Load 0 (idle, empty station) is
# always admissible, which is DWLC's starvation trigger. Fernandes, Thurer & Stevenson
# (2022, IJPR, doi:10.1080/00207543.2020.1857451) use processing-time load; here the load
# is counted in jobs. Applies regardless of SMARTSOM_PILOT; CONWIP is removed when set.
_RN = os.environ.get("SMARTSOM_RELEASE_N")
if _RN:
    from smartsom.engine import central_control as _cc2
    _RN = int(_RN)
    _cand = _cc2.CentralControl.candidates
    _init2 = _cc2.CentralControl.__init__

    def _cc_init2(self, core, settings=None):
        _init2(self, core, settings)
        self.wip_limit = None
    _cc2.CentralControl.__init__ = _cc_init2

    def _dwlc_candidates(self):
        core, protocol = self.core, self.protocol
        out, load = [], {}
        for c in _cand(self):
            if c.kind == "transport" and not core.agvs[c.vehicle]["job"] and \
                    core.roles.get(core.jobs[c.job]["location"]) == "system_input":
                d = c.destination
                if d not in load:
                    m = protocol.station.get(d)
                    cap = (1 + sum(core.capacity[core.pre[m]].values())
                           + sum(core.capacity[core.post[m]].values())) if m else None
                    load[d] = (cap - protocol.quota(d)) if m else 0
                _DW["input"] += 1
                if _DBG and _DW["input"] % 2000 == 0:
                    open(_DBG, "a").write(f"{os.getpid()} {dict(_DW)} load={load}\n")
                if load[d] >= _RN:
                    _DW["blocked"] += 1
                    continue
            out.append(c)
        return tuple(out)
    _cc2.CentralControl.candidates = _dwlc_candidates
    import collections as _col, atexit as _ax
    _DW = _col.Counter()
    _DBG = os.environ.get("SMARTSOM_RELEASE_DEBUG")
    if _DBG:
        _ax.register(lambda: open(_DBG, "a").write(f"{os.getpid()} {dict(_DW)}\n"))

# exp6 speed-up (2026-12-01): SMARTSOM_RELEASE_FAST=1 drops input jobs whose every destination is
# already at the release load limit BEFORE the base generator expands them into
# (job x vehicle x destination) candidates. The final candidate tuple is identical to the slow path.
if _RN and os.environ.get("SMARTSOM_RELEASE_FAST") == "1":
    _slow_dwlc = _cc2.CentralControl.candidates

    def _fast_dwlc_candidates(self):
        core, protocol = self.core, self.protocol
        load = {}

        def ld(d):
            if d not in load:
                m = protocol.station.get(d)
                cap = (1 + sum(core.capacity[core.pre[m]].values())
                       + sum(core.capacity[core.post[m]].values())) if m else None
                load[d] = (cap - protocol.quota(d)) if m else 0
            return load[d]
        had = "ready" in vars(protocol)
        orig = protocol.ready

        def ready(owner):
            js = orig(owner)
            if core.roles.get(owner) == "system_input":
                js = tuple(j for j in js
                           if any(ld(d) < _RN for d in protocol.destination_owners(j)))
            return js
        protocol.ready = ready
        try:
            return _slow_dwlc(self)
        finally:
            if had:
                protocol.ready = orig
            else:
                del protocol.ready
    _cc2.CentralControl.candidates = _fast_dwlc_candidates

# Pilot diagnostic (evaluation only): force one processing mode, e.g. fast.
_FM = os.environ.get("SMARTSOM_FORCE_MODE")
if _FM:
    from smartsom.engine import central_control as _cc3
    _prev_cand = _cc3.CentralControl.candidates
    def _forced_mode_candidates(self):
        res = _prev_cand(self)
        has = {(c.job, c.machine) for c in res if c.kind == "process" and c.mode == _FM}
        return [c for c in res if not (c.kind == "process" and c.mode != _FM
                                       and (c.job, c.machine) in has)]
    _cc3.CentralControl.candidates = _forced_mode_candidates
