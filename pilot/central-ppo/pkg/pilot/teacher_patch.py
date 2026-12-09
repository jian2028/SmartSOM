"""Pilot runtime patch (outside repo): rule-teacher warm start + decaying KL anchor.

Activated by env PILOT_TEACHER="PICKUP,JOB,DELIVERY,MACHINE" (e.g. HPOF,SRPT,LPWF,SRPT).

Episode clock = BasePPO.update_calls (update_trigger: episode -> one update per
training episode).

* BC phase (update_calls < PILOT_BC_EPISODES): during training rollouts the
  executed action is the teacher's choice; the actor loss is cross-entropy to the
  teacher (no PPO term); the critic learns teacher-rollout returns as usual.
* PPO phase: normal PPO sampling/loss plus beta * CE(teacher) with
  beta = PILOT_KL0 * max(0, 1 - (update_calls - BC) / PILOT_KL_EPISODES).
  (CE to a deterministic teacher = KL(teacher || policy) up to a constant.)

Evaluation (training=False) is untouched: no teacher, policy argmax.
Teacher processing mode: PILOT_TEACHER_MODE (default normal); CONWIP is NOT touched.
"""

import os

import torch
from torch import nn

from smartsom.engine import central_control as cc
from smartsom.learning.ppo import learner as L

SPEC = os.environ["PILOT_TEACHER"].split(",")
MODE = os.environ.get("PILOT_TEACHER_MODE", "normal")
# "mixed:normal,fast" -> each teacher process decision uses a uniformly random mode from the list
MIXED = MODE[6:].split(",") if MODE.startswith("mixed:") else None
MARGINAL = os.environ.get("PILOT_MODE_MARGINAL") == "1"  # imitate job/machine only; mode left free
KL_FLOOR = float(os.environ.get("PILOT_KL_FLOOR", "0"))
# BC phase: soft target spread uniformly over the teacher job/machine's mode copies (mode left undecided)
BC_MODE_UNIFORM = os.environ.get("PILOT_BC_MODE_UNIFORM") == "1"
# PPO phase: hinge penalty when the within-(job,machine) mode entropy drops below a floor
MODE_ENT_FLOOR = float(os.environ.get("PILOT_MODE_ENT_FLOOR", "0"))
MODE_ENT_COEF = float(os.environ.get("PILOT_MODE_ENT_COEF", "0"))
import random as _random
_RNG = _random.Random(int(os.environ.get("PILOT_TEACHER_SEED", "0")))
BC = int(os.environ.get("PILOT_BC_EPISODES", "0"))
KL0 = float(os.environ.get("PILOT_KL0", "0"))
KLN = max(1, int(os.environ.get("PILOT_KL_EPISODES", "1")))
BC_LR = float(os.environ.get("PILOT_BC_LR", "0"))  # learning rate during the BC phase (0 = config lr)

PICKUP = ("NPF", "LWF", "EDSF", "HPOF", "MRSF")
JOB = ("EDD", "SLACK", "SRPT", "LWT")
DELIVERY = ("NDF", "LPWF", "LPOF", "SPTD", "LRMF")
MACHINE = ("EDD", "SPT", "SRPT", "FIFO")
CTRL = {}

_init = cc.CentralControl.__init__


def _hook_init(self, core, settings=None):
    _init(self, core, settings)
    CTRL["c"] = self


cc.CentralControl.__init__ = _hook_init


def _pick(catalog, rule, scorer, items):
    order = [rule] + [r for r in catalog if r != rule]
    for r in order:
        scored = [(scorer(r, it), it) for it in items]
        scored = [(s, it) for s, it in scored if s is not None]
        if scored:
            return min(scored, key=lambda x: (x[0], str(x[1])))[1]
    return None


def teacher_identity(request):
    """Same composite rule as tools/central_rules_eval.py (fixed SPEC, fixed MODE)."""
    c = CTRL.get("c")
    if c is None or SPEC == ["none"]:  # PILOT_TEACHER=none: no teacher at all (mode-entropy floor/logging only)
        return None
    core, p = c.core, c.protocol
    cands = request.candidates
    work = [t for t in cands if t.kind != "advance"]
    if not work:
        return cands[-1].identity
    tick = core.tick

    def jobfacts(j):
        row = core.jobs[j]
        due = core.demands[row["demand"]].due_at - tick
        return due, p.remaining_work(j), tick - row["since"]

    proc = [t for t in work if t.kind == "process"]
    if proc:
        mode = _RNG.choice(MIXED) if MIXED else MODE
        chosen = [t for t in proc if t.mode in (None, mode)] or proc

        def ms(rule, t):
            due, w, wait = jobfacts(t.job)
            return {"EDD": due, "SPT": p.nominal(t.job, t.machine), "SRPT": w,
                    "FIFO": -wait}[rule]

        return _pick(MACHINE, SPEC[3], ms, chosen).identity
    trans = [t for t in work if t.kind == "transport"]
    if not trans:
        return None
    vehicle = min({t.vehicle for t in trans})
    vt = [t for t in trans if t.vehicle == vehicle]
    state = core.agvs[vehicle]
    here = state["cell"]
    if not state["job"]:
        sources = sorted({core.jobs[t.job]["location"] for t in vt})

        def ps(rule, src):
            ready = [j for j in p.ready(src) if any(t.job == j for t in vt)]
            if rule == "NPF":
                return p.routes.to_owner(here, src)
            if not ready:
                return None
            if rule == "LWF":
                return -max(jobfacts(j)[2] for j in ready)
            if rule == "EDSF":
                return min(jobfacts(j)[0] for j in ready)
            if rule == "HPOF":
                if core.roles[src] != "machine_post":
                    return None
                return -len(p.items(src)) / sum(core.capacity[src].values())
            if rule == "MRSF":
                return -len(ready)

        src = _pick(PICKUP, SPEC[0], ps, sources)
        jobs = sorted({t.job for t in vt if core.jobs[t.job]["location"] == src})

        def js(rule, j):
            due, w, wait = jobfacts(j)
            return {"EDD": due, "SLACK": due - w, "SRPT": w, "LWT": -wait}[rule]

        job = _pick(JOB, SPEC[1], js, jobs)
        origin = src
    else:
        job, origin = state["job"], None
    tasks = [t for t in vt if t.job == job]

    def ds(rule, t):
        d = t.destination
        m = p.station.get(d)
        if rule == "NDF":
            start = p.routes.ports[origin] if origin else None
            return (p.routes.to_owner(here, d) if origin is None
                    else min(p.routes.to_owner(cell, d) for cell in start))
        if m is None:
            return None
        if rule == "LPWF":
            return sum(p.nominal(j, m) for j in p.items(core.pre[m]))
        if rule == "LPOF":
            return len(p.items(d)) / sum(core.capacity[d].values())
        if rule == "SPTD":
            return p.nominal(job, m)
        if rule == "LRMF":
            return p.current_standard_work(m)

    pick = _pick(DELIVERY, SPEC[2], ds, tasks)
    return pick.identity if pick is not None else None


STATS = {"decisions": 0, "teacher_found": 0, "agree": 0}
MODES = {}  # ("argmax"|"executed", mode) -> count over process decisions
MODE_H = {"sum": 0.0, "n": 0}  # within-(job,machine) mode entropy seen in updates


def teacher_set(request, teacher):
    """Indices sharing the teacher's job/machine (any mode) when MARGINAL, else [teacher]."""
    if teacher < 0:
        return []
    t = request.candidates[teacher]
    if not MARGINAL or t.kind != "process":
        return [teacher]
    return [i for i, c in enumerate(request.candidates)
            if c.kind == "process" and c.job == t.job and c.machine == t.machine]


def _choose(self, request, critic):
    deterministic = len({c.action for c in request.candidates}) == 1
    if deterministic and not self.training:
        return request.candidates[0].action
    teacher = -1
    if self.training:
        ident = teacher_identity(request)
        if ident is not None:
            for i, c in enumerate(request.candidates):
                if c.identity == ident:
                    teacher = i
                    break
    with torch.no_grad():
        model = self.models[self.ownership.key(request)]
        inputs = self.pack(
            [request],
            [critic] if self.training else None,
            self.options.count_scale,
            allow_empty_wait=self.options.allow_empty_wait,
        )
        if self.training:
            logits, value = model(inputs)
        else:
            logits = model.actor(inputs)
        probs = torch.softmax(logits[0], 0)
        if self.training and self.update_calls < BC and teacher >= 0 and torch.isfinite(logits[0][teacher]):
            index = teacher
        else:
            index = (
                int(torch.multinomial(probs, 1, generator=self.generator))
                if self.selection == "sample"
                else int(logits[0].argmax())
            )
        log_prob = float(torch.log_softmax(logits[0], 0)[index])
    if self.training:
        tset = teacher_set(request, teacher)
        top = int(logits[0].argmax())
        STATS["decisions"] += 1
        STATS["teacher_found"] += teacher >= 0
        STATS["agree"] += top in tset
        for tag, i in (("argmax", top), ("executed", index)):
            c = request.candidates[i]
            if c.kind == "process" and c.mode is not None:
                MODES[tag, c.mode] = MODES.get((tag, c.mode), 0) + 1
        tset = [i for i in tset if torch.isfinite(logits[0][i])]
        sel = request.candidates[index]
        mset = ([i for i, c in enumerate(request.candidates)
                 if c.kind == "process" and c.job == sel.job and c.machine == sel.machine
                 and torch.isfinite(logits[0][i])] if sel.kind == "process" else [])
        if teacher >= 0 and not tset:
            teacher = -1  # teacher action masked by the network (e.g. ADVANCE mask)
        self.records.append(
            {
                "request": request,
                "critic": critic,
                "index": index,
                "action": request.candidates[index].identity,
                "log_prob": log_prob,
                "value": float(value[0]),
                "actor_mask": not deterministic,
                "teacher": teacher,
                "teacher_set": tset if teacher >= 0 else [],
                "mode_set": mset if len(mset) > 1 else [],
            }
        )
    candidate = request.candidates[index]
    return (
        candidate.identity
        if self.options.control == "base"
        and not self.options.action_representation.merge_aliases
        else candidate.action
    )


def _beta(calls):
    if calls < BC:
        return 1.0
    return max(KL_FLOOR, KL0 * max(0.0, 1.0 - (calls - BC) / KLN))


ENT_DECAY = os.environ.get("PILOT_ENT_DECAY") == "1"


def _ent_coef(self, settings):
    """exp11: entropy coefficient decays linearly to 0 over lr_decay_updates update calls (same clock as LR)."""
    if not ENT_DECAY:
        return settings.entropy
    progress = min(1.0, self.update_calls / settings.lr_decay_updates)
    return settings.entropy * (1.0 - progress)


def _update(self, rewards, *, terminal, final_critic, prepared=False):
    from smartsom.learning.diagnostics import UpdateDiagnostics
    from smartsom.learning.returns import prepare_returns

    bc_phase = self.update_calls < BC
    beta = _beta(self.update_calls)
    losses = {}
    stepped = False
    diagnostics = UpdateDiagnostics()
    for group in self.groups:
        rows = [r for r in self.records if r["request"].group == group]
        if not rows:
            continue
        settings = self.ownership.options[group]
        if not prepared:
            prepare_returns(
                rows, rewards, settings, terminal=terminal, final_critic=final_critic,
                model_for=lambda request: self.models[self.ownership.key(request)],
                split_stages=self.options.learning_policy.split_stages,
            )
        advantages = torch.tensor([r["raw_advantage"] for r in rows])
        advantages = (advantages - advantages.mean()) / advantages.std(
            unbiased=False).clamp(min=1e-6)
        for row, adv in zip(rows, advantages, strict=True):
            row["advantage"] = float(adv)
        group_rows = rows
        epochs_run = {}
        for key in self.ownership.keys[group]:
            if self.ownership.is_frozen(key):
                continue
            rows = [r for r in group_rows if self.ownership.key(r["request"]) == key]
            if not rows:
                continue
            encoded = (L.encode_requests([r["request"] for r in rows])
                       if self.pack is L.pack else None)
            if bc_phase and BC_LR > 0:
                for pg in self.optimizers[key].param_groups:
                    pg["lr"] = BC_LR
            elif settings.lr_final_fraction is not None:
                for pg in self.optimizers[key].param_groups:
                    pg["lr"] = self.scheduled_lr(settings)
            elif BC > 0:
                for pg in self.optimizers[key].param_groups:
                    pg["lr"] = settings.learning_rate
            epochs = 0
            ce_sum, ce_n, agree = 0.0, 0, 0
            for _ in range(settings.epochs):
                epochs += 1
                epoch_kl = []
                self.rng.shuffle(rows)
                for offset in range(0, len(rows), settings.batch_size):
                    batch = rows[offset: offset + settings.batch_size]
                    inputs = self.pack(
                        [r["request"] for r in batch], [r["critic"] for r in batch],
                        self.options.count_scale, encoded=encoded,
                        allow_empty_wait=self.options.allow_empty_wait,
                    )
                    logits, values = self.models[key](inputs)
                    distribution = torch.distributions.Categorical(logits=logits)
                    selected = torch.tensor([r["index"] for r in batch])
                    old = torch.tensor([r["log_prob"] for r in batch])
                    ratio = (distribution.log_prob(selected) - old).exp()
                    advantage = torch.tensor([r["advantage"] for r in batch])
                    actor_mask = torch.tensor([r["actor_mask"] for r in batch])
                    contributions = torch.minimum(
                        ratio * advantage,
                        ratio.clamp(1 - settings.clip, 1 + settings.clip) * advantage,
                    )
                    actor = -(contributions * actor_mask).sum() / actor_mask.sum().clamp(min=1)
                    teach = torch.tensor([r.get("teacher", -1) for r in batch])
                    tmask = (teach >= 0) & actor_mask
                    if beta > 0 and bool(tmask.any()):
                        logp = torch.log_softmax(logits, -1)
                        sets = torch.zeros_like(logits, dtype=torch.bool)
                        for b, r in enumerate(batch):
                            if r.get("teacher", -1) >= 0:
                                sets[b, r.get("teacher_set") or [r["teacher"]]] = True
                        sets &= tmask[:, None]
                        # -log sum_{a in teacher set} pi(a); equals plain CE when the set is one action
                        if bc_phase and BC_MODE_UNIFORM:
                            # cross-entropy to a uniform target over the set: -mean_{a in set} log pi(a)
                            ce_all = -(logp.masked_fill(~sets, 0.0).sum(-1)
                                       / sets.sum(-1).clamp(min=1))
                        else:
                            ce_all = -torch.logsumexp(logp.masked_fill(~sets, float("-inf")), -1)
                        ce_all = torch.where(tmask, ce_all, torch.zeros_like(ce_all))
                        ce = ce_all.sum() / tmask.sum()
                        with torch.no_grad():
                            ce_sum += float(ce) * int(tmask.sum())
                            ce_n += int(tmask.sum())
                            agree += int((sets.gather(1, logits.argmax(-1)[:, None]).squeeze(1) & tmask).sum())
                    else:
                        ce = torch.zeros(())
                    target = torch.tensor([r["return"] for r in batch])
                    critic_loss = nn.functional.smooth_l1_loss(values, target)
                    entropy = distribution.entropy()
                    msets = torch.zeros_like(logits, dtype=torch.bool)
                    for b, r in enumerate(batch):
                        if r.get("mode_set"):
                            msets[b, r["mode_set"]] = True
                    mrows = msets.any(-1)
                    if bool(mrows.any()):
                        ml = logits.masked_fill(~msets, float("-inf"))[mrows]
                        mlp = torch.log_softmax(ml, -1)
                        mh = -(mlp.exp() * mlp.masked_fill(~msets[mrows], 0.0)).sum(-1)
                        mode_pen = torch.relu(MODE_ENT_FLOOR - mh).mean()
                        with torch.no_grad():
                            MODE_H["sum"] += float(mh.sum()); MODE_H["n"] += int(mrows.sum())
                    else:
                        mode_pen = torch.zeros(())
                    if bc_phase:
                        loss = ce + critic_loss
                    else:
                        loss = (actor + critic_loss - _ent_coef(self, settings) * entropy.mean() + beta * ce
                                + MODE_ENT_COEF * mode_pen)
                    with torch.no_grad():
                        log_ratio = (distribution.log_prob(selected) - old).clamp(-20, 20)
                        ratio = log_ratio.exp()
                        if settings.target_kl is not None and not bc_phase:
                            epoch_kl += L.kl_terms(log_ratio, actor_mask)
                        diagnostics.add(
                            batch,
                            {
                                "actor_loss": (-torch.minimum(ratio * advantage, ratio.clamp(1 - settings.clip, 1 + settings.clip) * advantage)).tolist(),
                                "entropy": entropy.tolist(),
                                "approx_kl": (ratio - 1 - log_ratio).tolist(),
                                "clip_fraction": ((ratio - 1).abs() > settings.clip).float().tolist(),
                            },
                            mask=actor_mask.tolist(),
                        )
                        diagnostics.add(
                            batch,
                            {"critic_loss": nn.functional.smooth_l1_loss(
                                values, target, reduction="none").tolist()},
                        )
                    if not torch.isfinite(loss):
                        raise FloatingPointError("non-finite pilot PPO loss")
                    optimizer = self.optimizers[key]
                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.models[key].parameters(), 1.0)
                    optimizer.step()
                    self.updates += 1
                    stepped = True
                    losses[group] = {
                        "actor": float(torch.nan_to_num(actor.detach(), posinf=1e6, neginf=-1e6)),
                        "critic": float(critic_loss.detach()),
                        "decisions": len(rows),
                    }
                if (settings.target_kl is not None and epoch_kl
                        and sum(epoch_kl) / len(epoch_kl) > 1.5 * settings.target_kl):
                    break
            epochs_run[key] = epochs
        losses.setdefault(group, {})["decisions"] = len(group_rows)
        losses[group]["update_diagnostics"] = diagnostics.summary(group)
        losses[group]["pilot_teacher"] = {
            "beta": beta,
            "bc_phase": float(bc_phase),
            "ce": ce_sum / max(1, ce_n),
            "agree": agree / max(1, ce_n),
            "rollout_agree": STATS["agree"] / max(1, STATS["decisions"]),
            "teacher_found": STATS["teacher_found"] / max(1, STATS["decisions"]),
        }
        for tag in ("argmax", "executed"):
            n = sum(v for (t, _), v in MODES.items() if t == tag)
            for m in ("slow", "normal", "fast"):
                losses[group]["pilot_teacher"][f"{tag}_{m}"] = MODES.get((tag, m), 0) / max(1, n)
        try:
            from pilot import shaping as _sh
            losses[group]["pilot_teacher"]["shaping_total"] = _sh.STATS["total"]
            losses[group]["pilot_teacher"]["shaping_mismatch"] = _sh.STATS["mismatch"] / max(1, _sh.STATS["calls"])
            _sh.STATS.update(calls=0, mismatch=0, total=0.0)
        except Exception:
            pass
        losses[group]["pilot_teacher"]["mode_entropy"] = MODE_H["sum"] / max(1, MODE_H["n"])
        losses[group]["pilot_teacher"]["entropy_coef"] = _ent_coef(self, settings)
        MODE_H.update(sum=0.0, n=0)
        MODES.clear()
        STATS.update(decisions=0, teacher_found=0, agree=0)
        if epochs_run:
            losses[group]["epochs_run"] = {"min": min(epochs_run.values()),
                                           "max": max(epochs_run.values())}
        if settings.lr_final_fraction is not None:
            losses[group]["learning_rate"] = self.scheduled_lr(settings)
    if stepped:
        self.update_calls += 1
    self.records = []
    self.last_losses = losses
    return losses


L.BasePPO.choose = _choose
L.BasePPO.update = _update
