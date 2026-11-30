"""Read-only export of current-runtime runs into a cross-machine results ledger.

Each top-level run becomes one deterministic `smartsom.ledger-entry/v1` JSON file.
Run directories are never modified; the ledger is a reconstructible derivative.
See docs/results-ledger-contract.md.
"""

import csv
import hashlib
import json
import math
import os
import re
import socket
import subprocess
from functools import cache
from pathlib import Path

from smartsom.config.launch import project_root
from smartsom.telemetry.monitor_summary import (
    EXCLUDED_PARTS,
    _read_json,
    _record_bucket,
    discover_top_level_runs,
    summarize_run,
)

ENTRY_SCHEMA = "smartsom.ledger-entry/v1"
METRICS_SCHEMA = "smartsom.ledger-metrics/v1"
EXTRACTOR = {"tool": "smartsom runs --export-ledger", "version": 1}
CURRENT_RUNTIME = "smartsom.current-runtime/v1"
UNFINISHED = {"active", "queued", "paused"}
# A run whose status cannot be read may still be starting; treat it as unfinished.
UNKNOWN_STATUSES = {"unknown"}
CATEGORIES = ("train", "evaluate", "smoke", "calibrate")
# Porcelain v2 entries that describe tracked changes; untracked "?" and ignored "!"
# files do not change the source a run executed.
# evidence.source_identity() records `git status --porcelain=v2 --branch`.
STATUS_FORMAT = "porcelain-v2-branch"
TRACKED_CHANGE_PREFIXES = ("1 ", "2 ", "u ")


def _hidden(path: Path, roots) -> bool:
    """Hidden components below a scanned root (e.g. `.ci-tmp`), not above it."""
    for root in roots:
        root = Path(root).expanduser().resolve()
        if path.is_relative_to(root):
            return any(p.startswith(".") for p in path.relative_to(root).parts)
    return False


def _clean(value):
    """Non-finite floats are missing values: JSON null, never NaN/Infinity tokens."""
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _clean(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_clean(item) for item in value]
    return value


def _first(*documents, key):
    for document in documents:
        value = document.get(key)
        if value:
            return value
    return None


def _tasks(facts: dict, plan: dict) -> list[str]:
    tasks = facts.get("tasks") or ([facts["task"]] if facts.get("task") else [])
    if not tasks and isinstance(plan.get("files"), list):
        tasks = [row.get("task") for row in plan["files"] if isinstance(row, dict)]
    if not tasks and plan.get("task"):
        tasks = [plan["task"]]
    return sorted({str(task) for task in tasks if task})


def _category(tasks: list[str]) -> str | None:
    if not tasks:
        return None
    for category in CATEGORIES:  # A run containing training is a training run.
        if category in tasks:
            return category
    return "other"


def _source(*documents) -> tuple[dict, dict]:
    source = _first(*documents, key="source") or {}
    if not isinstance(source, dict):
        source = {}
    # Batch plans store evidence.source_identity() ({"git": ...}); single runs store
    # reservation_runtime.source_identity() (flat commit, git under "environment").
    environment = source.get("environment")
    git = source.get("git") or (
        environment.get("git") if isinstance(environment, dict) else None
    )
    implementation = source.get("implementation_sha256") or _first(
        *documents, key="implementation_sha256"
    )
    if not isinstance(git, dict) or not git.get("commit"):
        reason = (
            "unavailable_at_launch"
            if isinstance(git, dict) and git.get("unavailable_reason")
            else "not_recorded"
        )
        return {"implementation_sha256": implementation}, {"source.git": reason}
    status = str(git.get("status") or "")
    if not status:
        tracked = bool(git.get("dirty"))
    elif git.get("status_format") == STATUS_FORMAT:
        tracked = any(
            line.startswith(TRACKED_CHANGE_PREFIXES) for line in status.splitlines()
        )
    else:  # Prefixes are only meaningful for porcelain v2; do not guess.
        tracked = None
    return {
        "commit": git["commit"],
        "branch": git.get("branch") or None,
        "dirty": bool(git.get("dirty")),
        "tracked_changes": tracked,
        "implementation_sha256": implementation,
    }, {}


def main_ancestry(repository: Path, main_ref: str):
    """Return a cached predicate: is a commit contained in `main_ref`? None if unknown."""

    @cache
    def contained(commit: str):
        try:
            result = subprocess.run(
                ["git", "merge-base", "--is-ancestor", commit, main_ref],
                cwd=repository,
                capture_output=True,
                timeout=30,
            )
        except (OSError, subprocess.SubprocessError):
            return None
        if result.returncode == 0:
            return True
        if result.returncode == 1:
            return False
        # 128: commit or ref unknown here. A commit absent locally may be merged
        # elsewhere; report "unknown" rather than a definitive False.
        return None

    return contained


def _formal(source: dict, on_main, missing: dict) -> tuple[bool | None, list[str]]:
    if not source.get("commit"):
        return None, [f"git-{missing.get('source.git', 'not_recorded')}"]
    reasons = []
    contained = on_main(source["commit"])
    if contained is None:
        return None, ["main-ref-unavailable"]
    if not contained:
        reasons.append("commit-not-on-main")
    if source["tracked_changes"] is None:
        return None, reasons + ["git-status-format-unknown"]
    if source["tracked_changes"]:
        reasons.append("tracked-changes")
    return not reasons, reasons


def _reports(root: Path) -> list[tuple[str, Path]]:
    found = []
    for directory, children, files in os.walk(root):
        children[:] = sorted(
            child
            for child in children
            if child not in EXCLUDED_PARTS and child != "trials"
        )
        here = Path(directory)
        if here.name == "report" and "summary.json" in files:
            study = here.parent.relative_to(root).as_posix()
            found.append((study, here))
    return sorted(found)


def _table(rows: list[dict]) -> dict:
    """Columnar form: repeated keys are stored once; missing cells stay null."""
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError("report rows must be a list of objects")
    columns = list(dict.fromkeys(key for row in rows for key in row))
    return {"columns": columns, "rows": [[row.get(c) for c in columns] for row in rows]}


def _per_seed(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    try:
        with path.open(newline="", encoding="utf-8") as stream:
            return [
                {key: (None if value == "" else value) for key, value in row.items()}
                for row in csv.DictReader(stream)
            ]
    except csv.Error as error:
        raise ValueError(f"malformed {path}") from error


def _metrics(root: Path) -> list[dict]:
    studies = []
    for study, report in _reports(root):
        summary = _read_json(report / "summary.json")
        studies.append(
            {
                "study": study,
                "schema": summary.get("schema"),
                "statistics": _table(summary.get("statistics") or []),
                "per_seed": _table(_per_seed(report / "metrics.csv")),
            }
        )
    return studies


def _display_path(path: Path) -> str:
    home = Path.home()
    return (
        f"~/{path.relative_to(home).as_posix()}"
        if path.is_relative_to(home)
        else str(path)
    )


def build_entry(root: Path, *, host_label: str, on_main, process_table=None):
    """Return (entry, metric studies) for a current-runtime run, or None otherwise."""
    root = Path(root).resolve()
    plan = _read_json(root / "plan.json")
    run_doc = _read_json(root / "run.json")
    manifest = _read_json(root / "manifest.json")
    if CURRENT_RUNTIME not in (
        plan.get("runtime_contract"),
        manifest.get("runtime_contract"),
    ):
        return None
    summary = summarize_run(root, process_table=process_table)
    absent, derived = {}, []

    if not _first(plan, run_doc, manifest, key="meta"):
        absent["meta"] = "not_recorded"
    facts = summary["facts"] if isinstance(summary["facts"], dict) else None
    facts = facts or None
    if facts is None:
        absent["facts"] = "not_recorded"
    tasks = _tasks(facts or {}, plan)
    if facts is None and tasks:
        derived.append("tasks")
    category = _category(tasks)
    if category is None:
        absent["category"] = "not_recorded"

    source, missing = _source(manifest, plan, run_doc)
    absent.update(missing)
    formal, formal_reasons = _formal(source, on_main, missing)

    bucket = _record_bucket(summary)
    unfinished = bucket in UNFINISHED or summary["status"] in UNKNOWN_STATUSES
    # Reports of unfinished runs are provisional and rewritten often; they are
    # exported once the run reaches a terminal state.
    metrics = [] if unfinished else _metrics(root)
    if not metrics:
        absent["metrics"] = (
            "pending"
            if unfinished
            else "failed"
            if bucket == "failed"
            else "not_recorded"
        )

    created = (facts or {}).get("created_at")
    if created is None:
        absent["created_at"] = "not_recorded"

    if metrics:
        names = set()
        for study in metrics:
            columns = study["statistics"]["columns"]
            if "metric" in columns:
                at = columns.index("metric")
                names.update(str(r[at]) for r in study["statistics"]["rows"] if r[at])
        metrics_summary = {
            "studies": [s["study"] for s in metrics],
            "names": sorted(names),
        }
    entry = {
        "schema": ENTRY_SCHEMA,
        "run_id": summary["id"],
        "host_label": host_label,
        "recorded_host": ((facts or {}).get("host") or {}).get("name"),
        "directory": _display_path(root),
        "source_format": CURRENT_RUNTIME + ("" if summary["facts"] else "+pre-meta"),
        "extracted_by": EXTRACTOR,
        "plan_schema": plan.get("schema") or manifest.get("schema"),
        "kind": summary["kind"],
        "tasks": tasks,
        "category": category,
        "status": summary["status"],
        "status_bucket": bucket,
        "created_at": created,
        "updated_at": summary["updated_at"],
        "lifecycle": "active",
        "source": source,
        "formal_eligible": formal,
        "formal_reasons": formal_reasons,
        "meta": summary["meta"],
        "facts": facts,
        "progress": summary["progress"],
        "wandb_url": summary["wandb_url"],
        "metrics": metrics_summary if metrics else None,
        "absent": absent,
        "derived": derived,
        "legacy_extra": {},
    }
    return _clean(entry), _clean(metrics)


def _file_stem(run_id: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", run_id):
        return run_id
    return "path-" + hashlib.sha256(run_id.encode()).hexdigest()[:32]


def _replace(path: Path, text: str) -> bool:
    if path.is_file() and path.read_text(encoding="utf-8") == text:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)
    return True


def _write(path: Path, document: dict, *, compact: bool = False) -> bool:
    text = json.dumps(
        document,
        ensure_ascii=False,
        indent=None if compact else 2,
        separators=(",", ":") if compact else None,
        sort_keys=True,
        default=str,
    )
    return _replace(path, text + "\n")


def _write_lines(path: Path, rows: list[dict]) -> bool:
    lines = (
        json.dumps(row, ensure_ascii=False, sort_keys=True, default=str) for row in rows
    )
    return _replace(path, "".join(line + "\n" for line in lines))


def _index_line(entry: dict) -> dict:
    effective = (entry.get("meta") or {}).get("effective") or {}
    return {
        "run_id": entry["run_id"],
        "title": effective.get("short_title"),
        "description": effective.get("short_description"),
        "auto_summary": (entry.get("meta") or {}).get("auto_summary"),
        "category": entry["category"],
        "status": entry["status"],
        "status_bucket": entry["status_bucket"],
        "lifecycle": entry["lifecycle"],
        "formal_eligible": entry["formal_eligible"],
        "created_at": entry["created_at"],
        "updated_at": entry["updated_at"],
        "has_metrics": entry["metrics"] is not None,
        "directory": entry["directory"],
    }


def _host_key(name) -> str:
    """Normalize a host name so `M5-Pro.local` and `m5-pro` compare equal."""
    name = str(name).strip().lower().rstrip(".")
    return name.removesuffix(".local")


def export_ledger(
    output: Path,
    *,
    host_label: str,
    roots=None,
    exclude=(),
    main_ref: str = "origin/main",
    repository: Path | None = None,
    process_table=None,
    on_main=None,
    local_host: str | None = None,
) -> dict:
    """Write entries, terminal metrics and an index; return counts of what happened.

    Each run is exported only by the machine it ran on: a run whose recorded host
    differs from `local_host` (default: this machine) is a copy and is skipped.
    Runs that predate recorded hosts can be skipped with `exclude` directories.
    Existing ledger files are never deleted: a run removed locally keeps its last entry.
    """
    if process_table is None:
        from smartsom.experiments.control import processes

        process_table = cache(processes)
    on_main = on_main or main_ancestry(repository or project_root(), main_ref)
    output = Path(output)
    local = _host_key(local_host or socket.gethostname())
    excluded = [Path(path).expanduser().resolve() for path in exclude]
    found: dict[str, tuple[dict, list, list[str]]] = {}
    counts = dict.fromkeys(
        (
            "written",
            "unchanged",
            "skipped_legacy",
            "skipped_hidden",
            "skipped_error",
            "skipped_excluded",
            "skipped_foreign",
        ),
        0,
    )
    for directory in discover_top_level_runs(roots):
        if _hidden(directory, roots or [project_root() / "runs"]):
            counts["skipped_hidden"] += 1
            continue
        if any(directory.resolve().is_relative_to(path) for path in excluded):
            counts["skipped_excluded"] += 1
            continue
        try:
            built = build_entry(
                directory,
                host_label=host_label,
                on_main=on_main,
                process_table=process_table,
            )
        except Exception:  # One malformed run must not stop the whole export.
            counts["skipped_error"] += 1
            continue
        if built is None:
            counts["skipped_legacy"] += 1
            continue
        entry, metrics = built
        recorded = entry["recorded_host"]
        if recorded and _host_key(recorded) != local:
            counts["skipped_foreign"] += 1  # The host that ran it exports it.
            continue
        previous = found.get(entry["run_id"])
        # A copied run directory keeps its ID; the most recently updated copy wins.
        if previous is None or (entry["updated_at"] or 0) > (
            previous[0]["updated_at"] or 0
        ):
            others = previous[2] + [previous[0]["directory"]] if previous else []
            found[entry["run_id"]] = (entry, metrics, others)
        else:
            previous[2].append(entry["directory"])
    index = []
    for run_id, (entry, metrics, others) in sorted(found.items()):
        stem = _file_stem(run_id)
        entry["other_locations"] = sorted(others)
        if metrics:
            relative = f"metrics/{stem}.json"
            entry["metrics"] = {"file": relative, **entry["metrics"]}
            _write(
                output / relative,
                {"schema": METRICS_SCHEMA, "run_id": run_id, "studies": metrics},
                compact=True,
            )
        changed = _write(output / "runs" / f"{stem}.json", entry)
        counts["written" if changed else "unchanged"] += 1
    # The index covers every entry in the ledger, including runs not seen this time,
    # so a changed or missing root never shrinks it.
    for path in sorted((output / "runs").glob("*.json")):
        try:
            index.append(_index_line(json.loads(path.read_text(encoding="utf-8"))))
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    index.sort(key=lambda line: str(line["run_id"]))
    _write_lines(output / "index.jsonl", index)
    counts["entries"] = len(found)
    return counts
