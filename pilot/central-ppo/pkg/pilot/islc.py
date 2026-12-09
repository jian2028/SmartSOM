"""ISL-C (pilot, outside repo): centralized adaptation of Jian's V2 ISL scorer.

Registered at runtime as ``smartsom.pilot_islc`` (see site2/sitecustomize.py) so
the component resolver and parallel evaluation treat it as a packaged target.

Differences from E1a-current (controllers/e1a):
* one branch per candidate kind -- process / release (transport whose job sits in
  the system input) / move (other transport) / advance -- each with its own
  candidate encoder and scoring head (V2: one Branch per decision point);
* candidate-conditioned attention over the downstream stations of the job
  (V2 ``relation``: ``View.station`` 9-d features of the compatible next machines)
  and, for transports, over the other vehicles committed to the source owner
  (V2 dispatcher ``peers``: arrived, distance, wait);
* the destination/processing station's own 9-d state, job due/work/wait, mode
  time scale and error rate as candidate features;
* no owner one-hots (size-invariant), shared global context encoder.
Critic: E1a global critic observation, 64x64 Tanh MLP (unchanged).
"""

import math

import numpy
import torch
from torch import nn

from smartsom.controllers.e1a.observation import Observation as E1aObservation
from smartsom.domain.observation_data import BaseInputs
from smartsom.representations.v2.facts import view


class Arrays(BaseInputs):
    """numpy payload holder; subclassing BaseInputs passes the public-data check."""

    def __init__(self, **arrays):
        object.__setattr__(self, "a", arrays)

    def __reduce__(self):
        return (_arrays, (self.a,))


def _arrays(a):
    return Arrays(**a)

KINDS = ("advance", "process", "release", "move")
MODES = {"slow": (1.2, 0.01), "normal": (1.0, 0.018), "fast": (0.8, 0.03)}
BASE = 15  # E1a candidate features
EXTRA = 8
STATION = 9
CAND = BASE + EXTRA + STATION  # station row gathered from the per-request table
ZERO_STATION = (0.0,) * STATION


def _fin(x, default=1.0):
    return x if math.isfinite(x) else default


class Observation:
    """Compact layout: one station table per request; candidates hold indices."""

    def __init__(self, time_scale, count_scale, distance_scale):
        self.base = E1aObservation(time_scale, count_scale)
        self.distance_scale = distance_scale

    def __call__(self, facts, request):
        out = self.base(facts, request)
        v = view(facts)
        f = v.f
        t, d = v.time, self.distance_scale
        machines = sorted(f.machines)
        index = {m: i for i, m in enumerate(machines)}
        table = tuple(tuple(_fin(x) for x in v.station(m)) for m in machines)
        kinds, rows, own, downs, terminals, vehs = [], [], [], [], [], []
        for c, base in zip(request.candidates, out["candidates"], strict=True):
            extra = [0.0] * EXTRA
            station, down, terminal, veh = -1, (), 0.0, ()
            if c.kind == "advance" or c.job is None:
                kind = 0
            else:
                due, work, wait = v.job(c.job)
                extra[0:3] = (due / t, work / t, wait / t)
                location = f.jobs[c.job]["location"]
                if c.kind == "process":
                    kind = 1
                    scale, error = MODES.get(c.mode, (1.0, 0.018))
                    extra[3:5] = (scale, error * 10)
                    rel_machine = c.machine
                else:
                    kind = 2 if f.roles.get(location) == "system_input" else 3
                    if location in f.capacity:
                        extra[5] = v.occupancy(location)
                    rel_machine = f.station.get(c.destination)
                    if rel_machine is not None:
                        extra[6] = v.occupancy(c.destination)
                    if c.vehicle is not None:
                        cell = f.agvs[c.vehicle]["cell"]
                        try:
                            dist = f.routes.to_owner(cell, location)
                        except Exception:
                            dist = 0.0
                        extra[7] = min(_fin(dist / d), 1.0)
                        if location in f.capacity:
                            veh = tuple(
                                (float(arrived), min(_fin(dist_ / d), 1.0), _fin(wait_ / t))
                                for vehicle, arrived, dist_, wait_ in v.vehicles(location)
                                if vehicle != c.vehicle
                            )
                if rel_machine is not None:
                    station = index.get(rel_machine, -1)
                    stations, term = v.next_stations(c.job, rel_machine)
                    down = tuple(index[m] for m in stations)
                    terminal = float(term)
            kinds.append(kind)
            rows.append(tuple(_fin(x, 0.0) for x in (*base, *extra)))
            own.append(station)
            downs.append(down)
            terminals.append(terminal)
            vehs.append(veh)
        n = len(rows)
        dmax = max((len(g) for g in downs), default=0)
        down = numpy.full((n, dmax), -1, dtype=numpy.int16)
        for i, g in enumerate(downs):
            down[i, : len(g)] = g
        vmax = max((len(g) for g in vehs), default=0)
        veh = numpy.zeros((n, vmax, 3), dtype=numpy.float32)
        vcount = numpy.zeros(n, dtype=numpy.int16)
        for i, g in enumerate(vehs):
            if g:
                veh[i, : len(g)] = g
                vcount[i] = len(g)
        # Compact numpy storage: rollout records keep these for a whole episode.
        return {
            "global": out["global"],
            "layout": out["layout"],
            "arrays": Arrays(
                stations=numpy.array(table, dtype=numpy.float32).reshape(-1, STATION),
                kinds=numpy.array(kinds, dtype=numpy.int8),
                candidates=numpy.array(rows, dtype=numpy.float32).reshape(n, BASE + EXTRA),
                own=numpy.array(own, dtype=numpy.int16),
                downstream=down,
                terminal=numpy.array(terminals, dtype=numpy.float32),
                vehicles=veh,
                vehicle_count=vcount,
            ),
        }


def create_observation(*, time_scale=200.0, count_scale=20.0, distance_scale=50.0):
    if min(time_scale, count_scale, distance_scale) <= 0:
        raise ValueError("observation scales must be positive")
    return Observation(time_scale, count_scale, distance_scale)


create_observation.OUTPUT_SCHEMA = "smartsom.pilot-islc/actor-v1"


def mlp(sizes, final=True, act=nn.ReLU):
    layers = []
    for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
        layers.append(nn.Linear(a, b))
        if final or i < len(sizes) - 2:
            layers.append(act())
    return nn.Sequential(*layers)


class Attention(nn.Module):
    """V2 Attention: peer MLP 32x32, scaled dot product, empty set -> exact zero."""

    def __init__(self, query, peer):
        super().__init__()
        self.encoder = mlp([peer, 32, 32])
        self.query = nn.Linear(query, 32)
        self.key = nn.Linear(32, 32)
        self.value = nn.Linear(32, 32)

    def forward(self, query, peers, mask):
        encoded = self.encoder(peers)
        q = self.query(query).unsqueeze(-2)
        scores = (q * self.key(encoded)).sum(-1) / (32**0.5)
        scores = scores.masked_fill(~mask, -1e9)
        weights = torch.softmax(scores, -1) * mask
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1)
        return (weights.unsqueeze(-1) * self.value(encoded)).sum(-2)


class Network(nn.Module):
    def __init__(self, value_head, advance_only_when_idle, global_width=None):
        super().__init__()
        self.layout = None
        self.advance_only_when_idle = advance_only_when_idle
        self.context = nn.Sequential(nn.LazyLinear(64), nn.ReLU())
        self.candidate = nn.ModuleList(mlp([CAND, 32, 32]) for _ in KINDS)
        self.down = nn.ModuleList(Attention(96, STATION) for _ in KINDS)
        self.veh = nn.ModuleList(Attention(96, 3) for _ in KINDS)
        self.score = nn.ModuleList(
            mlp([64 + 32 + 32 + 32 + 1, 64, 32, 1], final=False) for _ in KINDS
        )
        if value_head:
            self.critic = nn.Sequential(
                nn.LazyLinear(64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1)
            )

    def get_extra_state(self):
        return self.layout

    def set_extra_state(self, state):
        self.layout = state

    def check_layouts(self, layouts):
        for layout in layouts:
            if self.layout is not None and self.layout != layout:
                raise ValueError("network observation layout mismatch")
            self.layout = layout

    def actor(self, batch):
        self.check_layouts(batch["layouts"])
        common = self.context(batch["global"])[batch["rows"]]
        cand_all = batch["candidates"]
        kinds = batch["kinds"]
        scores = cand_all.new_zeros(len(cand_all))
        for k in range(len(KINDS)):
            sel = (kinds == k).nonzero(as_tuple=True)[0]
            if len(sel) == 0:
                continue
            cand = self.candidate[k](cand_all[sel])
            base = torch.cat([common[sel], cand], -1)
            down = self.down[k](base, batch["down"][sel], batch["down_mask"][sel])
            veh = self.veh[k](base, batch["veh"][sel], batch["veh_mask"][sel])
            scores[sel] = self.score[k](
                torch.cat([base, down, veh, batch["terminal"][sel, None]], -1)
            ).squeeze(-1)
        rows = batch["rows"]
        if self.advance_only_when_idle:
            advance = kinds == 0
            busy = torch.zeros(len(batch["global"]), dtype=torch.bool)
            busy[rows[~advance]] = True
            scores = scores.masked_fill(advance & busy[rows], -torch.inf)
        logits = scores.new_full((len(batch["global"]), batch["width"]), -torch.inf)
        return logits.index_put((rows, batch["columns"]), scores)

    def value(self, inputs):
        self.check_layouts([v["layout"] for v in inputs])
        return self.critic(
            torch.from_numpy(numpy.array([v["global"] for v in inputs], dtype=numpy.float32))
        ).squeeze(-1)

    def forward(self, batch):
        return self.actor(batch), self.value(batch["critics"])


def _padded(groups, width):
    n = max((len(g) for g in groups), default=0)
    n = max(n, 1)
    data = numpy.zeros((len(groups), n, width), dtype=numpy.float32)
    mask = numpy.zeros((len(groups), n), dtype=bool)
    for i, g in enumerate(groups):
        if g:
            data[i, : len(g)] = g
            mask[i, : len(g)] = True
    return torch.from_numpy(data), torch.from_numpy(mask)


def pack(requests, *, critics, options):
    counts, cands, kinds, terms, own, downs, vehs, vcounts, tables = ([] for _ in range(9))
    offset = 0
    for r in requests:
        x = r.inputs["arrays"].a
        n = len(x["kinds"])
        counts.append(n)
        cands.append(x["candidates"])
        kinds.append(x["kinds"])
        terms.append(x["terminal"])
        o = x["own"].astype(numpy.int64)
        own.append(numpy.where(o >= 0, o + offset, -1))
        d = x["downstream"].astype(numpy.int64)
        downs.append(numpy.where(d >= 0, d + offset, -1))
        vehs.append(x["vehicles"])
        vcounts.append(x["vehicle_count"])
        tables.append(x["stations"])
        offset += len(x["stations"])
    table = torch.from_numpy(numpy.concatenate(tables + [numpy.zeros((1, STATION), numpy.float32)]))
    empty = len(table) - 1
    total = sum(counts)
    own = numpy.concatenate(own)
    own = torch.from_numpy(numpy.where(own >= 0, own, empty))
    dw = max(1, max(d.shape[1] for d in downs))
    down_idx = numpy.full((total, dw), empty, dtype=numpy.int64)
    vw = max(1, max(v.shape[1] for v in vehs))
    veh = numpy.zeros((total, vw, 3), dtype=numpy.float32)
    row = 0
    for d, v in zip(downs, vehs):
        k = len(d)
        if d.shape[1]:
            down_idx[row : row + k, : d.shape[1]] = numpy.where(d >= 0, d, empty)
        if v.shape[1]:
            veh[row : row + k, : v.shape[1]] = v
        row += k
    down_idx = torch.from_numpy(down_idx)
    down_mask = down_idx != empty
    vcount = torch.from_numpy(numpy.concatenate(vcounts).astype(numpy.int64))
    veh_mask = torch.arange(vw)[None, :] < vcount[:, None]
    counts = torch.tensor(counts)
    rows = torch.repeat_interleave(torch.arange(len(requests)), counts)
    starts = torch.cumsum(counts, 0) - counts
    base = torch.from_numpy(numpy.concatenate(cands))
    return {
        "global": torch.from_numpy(
            numpy.array([r.inputs["global"] for r in requests], dtype=numpy.float32)
        ),
        "candidates": torch.cat([base, table[own]], -1),
        "kinds": torch.from_numpy(numpy.concatenate(kinds).astype(numpy.int64)),
        "terminal": torch.from_numpy(numpy.concatenate(terms)),
        "down": table[down_idx],
        "down_mask": down_mask,
        "veh": torch.from_numpy(veh),
        "veh_mask": veh_mask,
        "rows": rows,
        "columns": torch.arange(len(rows)) - starts[rows],
        "width": int(counts.max()),
        "critics": critics,
        "layouts": [r.inputs["layout"] for r in requests],
    }


def create_network(*, group, options, value_head, advance_only_when_idle=False):
    if advance_only_when_idle and not value_head:
        raise ValueError("advance_only_when_idle requires a policy-gradient learner")
    return Network(value_head, bool(advance_only_when_idle))


create_network.INPUT_SCHEMA = "smartsom.pilot-islc/actor-v1"
create_network.CRITIC_SCHEMA = "smartsom.e1a-current/critic-v1"
create_network.pack = pack
