# Results Ledger Export Contract (`smartsom.ledger-entry/v1`)

The ledger collects every current-runtime run from several machines into one
place that people, AI assistants and other tools can read without access to the
run directories. It is a reconstructible derivative: run directories are never
modified, and rerunning the export regenerates every file from local evidence.
A ledger entry is an index of recorded evidence, not a research claim.

## Command

```sh
uv run --no-sync smartsom runs --root runs --root artifacts \
  --export-ledger LEDGER/hosts/mac --host-label mac
```

- Read-only for runs; writes only under the output directory.
- `--host-label` is required and names the machine that exported the entries.
- `--main-ref` (default `origin/main`) defines formal eligibility. Fetch it first.
- Idempotent: unchanged content is not rewritten, so repeated exports on a
  quiet machine produce no Git diff. Existing ledger files are never deleted.
- `--exclude DIRECTORY` (repeatable) skips runs under that directory.
- Prints `{"entries", "written", "unchanged", "skipped_legacy",
  "skipped_hidden", "skipped_error", "skipped_excluded", "skipped_foreign"}`.

Only runs whose plan or manifest declares `runtime_contract:
smartsom.current-runtime/v1` are exported. Historical formats are counted as
`skipped_legacy` and are handled by separate extraction tools outside this
repository. Directories with a hidden path component (for example `.ci-tmp`)
are skipped.

Each run is exported only by the machine it ran on. A run whose `facts.host.name`
differs from this machine's host name (compared case-insensitively, ignoring a
`.local` suffix) is a copy and counts as `skipped_foreign`; the machine that ran
it exports it. Runs launched before `facts` existed record no host and are always
exported, so copies of such runs must be excluded with `--exclude`. When the same
run ID still appears in several local directories, the most recently updated
copy is exported and the others are listed in `other_locations`.

## Layout

```text
<output>/
  index.jsonl            one compact line per run, sorted by run_id
  runs/<run_id>.json     ledger entry
  metrics/<run_id>.json  smartsom.ledger-metrics/v1, terminal runs with reports only
```

Several machines write separate output directories (`hosts/<label>/`) so that
no two writers touch the same file. Because only the running machine exports a
run, a run ID appears under at most one host directory.

## Entry fields

| Field | Meaning |
| --- | --- |
| `run_id`, `directory`, `other_locations` | Identity and local paths (home shown as `~`). |
| `host_label`, `recorded_host` | Exporting machine; host recorded in `facts` at launch. |
| `source_format` | `smartsom.current-runtime/v1`, or `…+pre-meta` for runs launched before `meta`/`facts` existed. |
| `extracted_by` | Exporter name and version that produced the entry. |
| `plan_schema`, `kind`, `tasks`, `category` | Run shape; `category` is `train`, `evaluate`, `smoke`, `calibrate` or `other`. |
| `status`, `status_bucket` | Status and bucket as in the monitor summary contract. |
| `created_at`, `updated_at` | Unix seconds; `created_at` comes from `facts`. |
| `lifecycle` | Always `active` here. Retirement is a manual annotation kept beside the ledger, not decided by the exporter. |
| `source` | `commit`, `branch`, `dirty`, `tracked_changes`, `implementation_sha256`. |
| `formal_eligible`, `formal_reasons` | See below. |
| `meta`, `facts`, `progress`, `wandb_url` | As in `smartsom.monitor-summary/v1`. |
| `metrics` | `null`, or `{file, studies, names}` pointing at the metrics file. |
| `absent` | Field path → reason it has no value. |
| `derived` | Fields computed by the exporter rather than recorded by the run. |
| `legacy_extra` | Source fields with no place in this schema; always `{}` for current-runtime runs. |

### Missing values

A missing value is `null` (or absent from a table cell), never `0`, `"-"` or
`"N/A"`. When a whole field is missing, `absent` gives the reason:

- `not_recorded` — the run did not record it (for example `meta` before ADR 0085);
- `unavailable_at_launch` — recording was attempted and failed (for example Git
  unavailable in a sandbox);
- `pending` — the run is still active, queued or paused;
- `failed` — the run failed before producing it.

### Formal eligibility

`formal_eligible` is `true` only when the recorded commit is contained in
`--main-ref` and the recorded Git status has no tracked changes. Untracked files
do not change the executed source and are ignored; `dirty` still reports them.
Tracked changes are read from a status recorded as `porcelain-v2-branch`; a
status in any other or unrecorded format leaves `tracked_changes` as `null`.
Reasons are `commit-not-on-main`, `tracked-changes`, `git-not_recorded`,
`git-unavailable_at_launch`, `git-status-format-unknown` and
`main-ref-unavailable`; the last four leave `formal_eligible` as `null`. A stale
`--main-ref` reports a merged commit as `commit-not-on-main` until the next
export after a fetch. Eligibility only describes source identity. It is
not a formal-experiment authorization or a research claim.

## Metrics file (`smartsom.ledger-metrics/v1`)

Exported only once a run is terminal, because reports of unfinished runs are
provisional and change often. Each element of `studies` copies one
`report/` directory (study `.` is the run root):

```json
{"study": ".", "schema": "smartsom.research-report/v1",
 "statistics": {"columns": ["method", "metric", "mean"], "rows": [["base", "joint_cost", 3.5]]},
 "per_seed": {"columns": ["method", "seed", "joint_cost"], "rows": [["base", "101", "3.5"]]}}
```

`statistics` holds the report's `statistics` rows and `per_seed` the rows of
`metrics.csv`, both in columnar form. Values are copied unchanged; `per_seed`
cells remain CSV strings, and empty CSV cells become `null`.

## Versioning

Adding optional fields keeps `v1`. Renaming, removing or changing the meaning of
a field requires `v2` and an updated exporter; because the ledger is derived,
consumers regenerate it rather than migrating stored entries.
