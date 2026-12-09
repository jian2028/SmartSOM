# Centralized PPO pilot (exp26 small / exp29 medium) — as-run snapshot

**Pilot evidence only.** This directory is a verbatim copy of the out-of-repo
files that produced the centralized PPO pilot results of 12/7–12/8 (exp26 on the
small map, exp29 on the medium map). It is not a formal experiment, not a
supported feature, and not meant to be merged into `main` as is. It exists so
the exact code behind the reported numbers can be reviewed.

## Source identity

- Repository code: `main` at `3971175` (#52, 2026-11-30), exported unchanged.
  `src/` and `configs/` of the export are byte-identical to that commit.
- All PPO changes live here and are injected at interpreter start through
  Python's `sitecustomize` hook (`PYTHONPATH=<root>/exp22/site7`), switched by
  environment variables. Nothing under `src/` is modified.
- Files are copied as run (absolute paths, comments and unused switches kept).
  They are not ruff-clean; CI does not run on this branch.

## How the patches load

```
exp22/site7/sitecustomize.py      PILOT_GLOBAL_WIDTH: eager ISL-C input layers
  └ exp19/site5/sitecustomize.py  PILOT_ACTOR_NORM, PILOT_ADV_STATS
      └ site2/sitecustomize.py    PILOT_ISLC, PILOT_TEACHER, SMARTSOM_PILOT logger
          ├ tools/site/sitecustomize.py   deadlock/episode logger (LOG mode)
          ├ pkg/pilot/islc.py             ISL-C network, as smartsom.pilot_islc
          └ pkg/pilot/teacher_patch.py    replaces BasePPO.choose / BasePPO.update
```

Order matters: `site2` installs `teacher_patch`, which replaces
`BasePPO.update` with its own copy; `site5` then rewrites the advantage
normalization inside whichever `update` is installed.

## What is active in exp26 / exp29

Environment set by `exp26/run_exp26.sh` and `exp29/run_exp29.sh`:

| Variable | Value | Effect |
|---|---|---|
| `PILOT_ISLC` | 1 | ISL-C centralized network (`pkg/pilot/islc.py`), adapted from Jian's V2 ISL scorer |
| `PILOT_GLOBAL_WIDTH` | 1210 small / 4177 medium | eager `nn.Linear` for the ISL-C context and critic inputs, needed for parallel sampling |
| `PILOT_ACTOR_NORM` | 1 | advantage mean/std over actor (sampled, multi-candidate) rows only |
| `PILOT_TEACHER` | `none` | `teacher_patch` loads, but with no teacher: no behavior cloning, no KL anchor |
| `PILOT_BC_EPISODES`, `PILOT_KL0`, `PILOT_KL_FLOOR` | 0 | teacher terms off |
| `PILOT_ENT_DECAY` | 1 | entropy coefficient (0.003) decays linearly to 0 over `lr_decay_updates`, same clock as the LR decay |
| `PILOT_MODE_ENT_FLOOR`, `PILOT_MODE_ENT_COEF` | 0 | processing-mode entropy floor off (exp26 change vs exp22) |
| `SMARTSOM_PILOT` | `LOG` | logger only; does not change dynamics, CONWIP untouched |
| `PILOT_ADV_STATS` | path | read-only advantage diagnostics (`exp19/site5/advstats.py`) |

Present but **not used** by exp26/exp29: `pkg/pilot/reward_expected.py`
(`PILOT_EXPECTED_QUALITY`), `pkg/pilot/shaping.py` (`PILOT_SHAPING_C`), and the
rule-teacher paths of `teacher_patch.py`.

Fairness: default reward (`smartsom.rewards.default`), no shaping, no rule
teacher or BC, no CONWIP.

## Configuration

- `tools/make_exp.py` builds a run config from
  `experiments/v2/{small,medium}/morris-101/experiment.yaml` with the seed and
  protocol: 1000 training episodes, periodic evaluation every 50 episodes on 12
  cases, final evaluation of the episode-1000 checkpoint (argmax) on 80 cases.
- `tools/set_alg.py` swaps in `alg-I.yaml` and lowers
  `resources.guard.min_host_available_gib` to 3.
- The run script then sets `num_envs: 4` and `processes: 4`
  (4 parallel episodes per PPO update). Main PPO settings in `alg-I.yaml`:
  `learning_rate 3e-5`, `lr_decay_updates 250`, `target_kl 0.02`,
  `gamma 1.0`, GAE `lambda 0.95`, `entropy 0.003`.
- `exp26/I-103/experiment.yaml` and `exp29/I-101-med/experiment.yaml` are the
  generated configs of two actual runs.
- Medium only: `max_worker_rss_gib` was raised from 8 to 14 for operational
  reasons (memory), not a model change.

## Running

```bash
# ROOT holds exp19/, exp22/, site2/, pkg/, tools/ (this directory)
zsh exp26/run_exp26.sh $ROOT 1000 50 12 I 101
```

The scripts expect the export at `~/code/SmartSOM-pilot-3971175` with its
`.venv` (`uv sync --locked --extra learning --extra cpu`). `resume_exp*.sh`
continue a run stopped by the resource guard via `smartsom retry`.
