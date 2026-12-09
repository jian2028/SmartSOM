"""Per update: for sampled (training) decisions, count and mean advantage by chosen kind,
overall and restricted to rows that offered both release and move candidates."""
import json, os
import smartsom.learning.ppo.learner as L
OUT = os.environ["PILOT_ADV_STATS"]
K = ("advance", "process", "release", "move")
_orig = L.BasePPO.update
_n = [0]

def _kinds(rec):
    try:
        return rec["request"].inputs["arrays"].a["kinds"]
    except Exception:
        return None

def _update(self, rewards, *, terminal, final_critic, prepared=False):
    recs = list(self.records)
    out = _orig(self, rewards, terminal=terminal, final_critic=final_critic, prepared=prepared)
    try:
        acc = {"all": {k: [0, 0.0, 0.0] for k in K}, "mr": {k: [0, 0.0, 0.0] for k in K}}
        mr_rows = 0; mr_nrel = 0; mr_nmov = 0; mr_logp_rel = 0.0
        for r in recs:
            if "advantage" not in r or not r.get("actor_mask", True):
                continue
            ks = _kinds(r)
            if ks is None:
                continue
            k = K[int(ks[r["index"]])]
            a, raw = float(r["advantage"]), float(r.get("raw_advantage", 0.0))
            c = acc["all"][k]; c[0] += 1; c[1] += a; c[2] += raw
            has_rel, has_mov = bool((ks == 2).any()), bool((ks == 3).any())
            if has_rel and has_mov:
                mr_rows += 1; mr_nrel += int((ks == 2).sum()); mr_nmov += int((ks == 3).sum())
                c = acc["mr"][k]; c[0] += 1; c[1] += a; c[2] += raw
        _n[0] += 1
        row = {"update": _n[0], "mr_rows": mr_rows,
               "mr_cand_rel": mr_nrel / max(mr_rows, 1), "mr_cand_mov": mr_nmov / max(mr_rows, 1)}
        for s in ("all", "mr"):
            for k in K:
                n, a, raw = acc[s][k]
                row[f"{s}_{k}_n"] = n
                row[f"{s}_{k}_adv"] = a / n if n else None
                row[f"{s}_{k}_raw"] = raw / n if n else None
        os.makedirs(OUT, exist_ok=True)
        with open(os.path.join(OUT, f"adv-{os.getpid()}.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
    except Exception as e:  # diagnostic must never break training
        with open(os.path.join(OUT, "errors.txt"), "a") as f:
            f.write(repr(e) + "\n")
    return out

L.BasePPO.update = _update
