"""Cross-machine results ledger export (smartsom.ledger-entry/v1)."""

import json
from pathlib import Path

from smartsom.config.run_meta import resolved_meta
from smartsom.experiments.cli import main
from smartsom.telemetry.ledger_export import (
    CURRENT_RUNTIME,
    ENTRY_SCHEMA,
    METRICS_SCHEMA,
    export_ledger,
)

MAIN = "a" * 40
BRANCH = "b" * 40
UNTRACKED = "# branch.oid x\n? scripts/profiling/report.py"
TRACKED = "# branch.oid x\n1 .M N... 100644 100644 100644 a b src/x.py"


def _git(commit=MAIN, status=UNTRACKED, dirty=True):
    return {
        "git": {
            "commit": commit,
            "dirty": dirty,
            "status": status,
            "status_format": "porcelain-v2-branch",
        }
    }


def _run(
    root: Path,
    run_id: str,
    *,
    contract=CURRENT_RUNTIME,
    source=None,
    status="completed",
    meta=True,
    report=True,
):
    root.mkdir(parents=True)
    plan = {
        "schema": "smartsom.author-batch-plan/v1",
        "run_id": run_id,
        "runtime_contract": contract,
        "source": source if source is not None else _git(),
        "implementation_sha256": "c" * 64,
        "files": [{"id": "t1", "task": "train", "child": "trials/base/seed-101"}],
    }
    if meta:
        plan["meta"] = resolved_meta(
            {"short_title": "a5", "short_description": "K4 five AGVs"},
            fallback_title=root.name,
            auto_summary=None,
        )
        plan["facts"] = {
            "task": "train",
            "created_at": 1795770000.0,
            "host": {"name": "M5-Pro"},
            "algorithms": ["ppo"],
        }
    (root / "plan.json").write_text(json.dumps(plan))
    (root / "batch.json").write_text(json.dumps({"status": status}))
    if report:
        (root / "report").mkdir()
        (root / "report/summary.json").write_text(
            json.dumps(
                {
                    "schema": "smartsom.research-report/v1",
                    "statistics": [
                        {"method": "base", "metric": "joint_cost", "mean": 3.5},
                        {"method": "base", "metric": "drained", "mean": None},
                    ],
                }
            )
        )
        (root / "report/metrics.csv").write_text(
            "method,seed,joint_cost,drained\nbase,101,3.5,\n"
        )
    return root


def _export(tmp_path, roots, on_main=lambda commit: commit == MAIN, **options):
    options.setdefault("local_host", "M5-Pro")  # The fixture's recorded host.
    return export_ledger(
        tmp_path / "ledger",
        host_label="mac",
        roots=roots,
        process_table=lambda: [],
        on_main=on_main,
        **options,
    )


def _entry(tmp_path, run_id):
    return json.loads((tmp_path / "ledger/runs" / f"{run_id}.json").read_text())


def test_current_run_exports_entry_metrics_and_index(tmp_path):
    runs = tmp_path / "runs"
    _run(runs / "a5", "run1")
    counts = _export(tmp_path, [runs])
    assert counts["entries"] == 1 and counts["written"] == 1

    entry = _entry(tmp_path, "run1")
    assert entry["schema"] == ENTRY_SCHEMA
    assert entry["source_format"] == CURRENT_RUNTIME
    assert entry["category"] == "train" and entry["lifecycle"] == "active"
    assert entry["status_bucket"] == "completed"
    assert entry["recorded_host"] == "M5-Pro" and entry["host_label"] == "mac"
    # Untracked files alone do not change the executed source.
    assert entry["source"]["dirty"] and not entry["source"]["tracked_changes"]
    assert entry["formal_eligible"] is True and entry["formal_reasons"] == []
    assert entry["meta"]["effective"]["short_title"] == "a5"
    assert entry["metrics"] == {
        "file": "metrics/run1.json",
        "names": ["drained", "joint_cost"],
        "studies": ["."],
    }
    assert "metrics" not in entry["absent"]

    metrics = json.loads((tmp_path / "ledger/metrics/run1.json").read_text())
    assert metrics["schema"] == METRICS_SCHEMA
    (study,) = metrics["studies"]
    stats = study["statistics"]
    assert stats["columns"] == ["method", "metric", "mean"]
    assert ["base", "drained", None] in stats["rows"]  # Missing is null, not 0.
    assert study["per_seed"]["rows"] == [["base", "101", "3.5", None]]

    (line,) = (tmp_path / "ledger/index.jsonl").read_text().splitlines()
    assert json.loads(line)["title"] == "a5"


def test_pre_meta_run_records_absence_and_derives_tasks(tmp_path):
    runs = tmp_path / "runs"
    _run(runs / "old", "run2", meta=False)
    _export(tmp_path, [runs])
    entry = _entry(tmp_path, "run2")
    assert entry["source_format"] == CURRENT_RUNTIME + "+pre-meta"
    assert entry["facts"] is None and entry["created_at"] is None
    assert entry["absent"]["meta"] == "not_recorded"
    assert entry["absent"]["facts"] == "not_recorded"
    assert entry["tasks"] == ["train"] and entry["derived"] == ["tasks"]


def test_legacy_and_hidden_runs_are_skipped(tmp_path):
    runs = tmp_path / "runs"
    _run(runs / "legacy", "old", contract=None)
    _run(runs / ".ci-tmp" / "fixture", "fixture")
    counts = _export(tmp_path, [runs])
    assert counts["entries"] == 0
    assert counts["skipped_legacy"] == 1 and counts["skipped_hidden"] == 1


def test_formal_eligibility_reasons(tmp_path):
    runs = tmp_path / "runs"
    _run(runs / "branch", "r-branch", source=_git(commit=BRANCH))
    _run(runs / "tracked", "r-tracked", source=_git(status=TRACKED))
    _run(
        runs / "nogit",
        "r-nogit",
        source={"git": {"commit": None, "unavailable_reason": "sandbox"}},
    )
    flat = _git()["git"]
    _run(
        runs / "flat",
        "r-flat",
        source={"commit": MAIN, "dirty": False, "environment": {"git": flat}},
    )
    _export(tmp_path, [runs])
    assert _entry(tmp_path, "r-branch")["formal_reasons"] == ["commit-not-on-main"]
    assert _entry(tmp_path, "r-tracked")["formal_reasons"] == ["tracked-changes"]
    nogit = _entry(tmp_path, "r-nogit")
    assert nogit["formal_eligible"] is None
    assert nogit["absent"]["source.git"] == "unavailable_at_launch"
    assert _entry(tmp_path, "r-flat")["formal_eligible"] is True

    _export(tmp_path, [runs], on_main=lambda commit: None)
    assert _entry(tmp_path, "r-flat")["formal_reasons"] == ["main-ref-unavailable"]


def test_unfinished_run_defers_provisional_metrics(tmp_path):
    runs = tmp_path / "runs"
    _run(runs / "live", "r-live", status="running")
    _export(tmp_path, [runs])
    entry = _entry(tmp_path, "r-live")
    assert entry["metrics"] is None and entry["absent"]["metrics"] == "pending"
    assert not (tmp_path / "ledger/metrics/r-live.json").exists()


def test_export_is_idempotent_and_merges_copies(tmp_path):
    first, second = tmp_path / "server-copy", tmp_path / "runs"
    _run(first / "a5", "same")
    _run(second / "a5", "same")
    counts = _export(tmp_path, [first, second])
    assert counts["entries"] == 1
    entry = _entry(tmp_path, "same")
    assert len(entry["other_locations"]) == 1
    assert entry["directory"] not in entry["other_locations"]

    again = _export(tmp_path, [first, second])
    assert again["written"] == 0 and again["unchanged"] == 1


def test_cli_requires_host_label(tmp_path, capsys):
    runs = tmp_path / "runs"
    _run(runs / "a5", "cli1")
    output = tmp_path / "ledger"
    assert main(["runs", "--root", str(runs), "--export-ledger", str(output)]) == 2
    assert "--host-label" in capsys.readouterr().err
    assert not output.exists()


def test_malformed_run_is_skipped_without_stopping_export(tmp_path):
    runs = tmp_path / "runs"
    bad = _run(runs / "bad", "r-bad")
    (bad / "report/summary.json").write_text(json.dumps({"statistics": {"a": 1}}))
    plan = json.loads((bad / "plan.json").read_text())
    plan["source"] = {"environment": "not-a-dict"}
    (bad / "plan.json").write_text(json.dumps(plan))
    _run(runs / "good", "r-good")
    counts = _export(tmp_path, [runs])
    assert counts["skipped_error"] == 1 and counts["entries"] == 1


def test_non_finite_values_become_null(tmp_path):
    runs = tmp_path / "runs"
    run = _run(runs / "nan", "r-nan")
    (run / "report/summary.json").write_text(
        '{"statistics": [{"metric": "joint_cost", "mean": NaN}]}'
    )
    _export(tmp_path, [runs])
    text = (tmp_path / "ledger/metrics/r-nan.json").read_text()
    assert "NaN" not in text
    rows = json.loads(text)["studies"][0]["statistics"]["rows"]
    assert rows == [["joint_cost", None]]


def test_index_keeps_entries_when_root_is_missing(tmp_path):
    runs = tmp_path / "runs"
    _run(runs / "a5", "kept")
    _export(tmp_path, [runs])
    _export(tmp_path, [tmp_path / "unmounted"])
    (line,) = (tmp_path / "ledger/index.jsonl").read_text().splitlines()
    assert json.loads(line)["run_id"] == "kept"


def test_hidden_ancestor_of_root_does_not_hide_runs(tmp_path):
    runs = tmp_path / ".hidden" / "runs"
    _run(runs / "a5", "visible")
    assert _export(tmp_path, [runs])["entries"] == 1


def test_unknown_status_defers_metrics(tmp_path):
    runs = tmp_path / "runs"
    run = _run(runs / "new", "r-new")
    (run / "batch.json").unlink()
    _export(tmp_path, [runs])
    entry = _entry(tmp_path, "r-new")
    assert entry["status"] == "unknown" and entry["absent"]["metrics"] == "pending"


def test_status_in_unknown_format_leaves_eligibility_unknown(tmp_path):
    runs = tmp_path / "runs"
    # A dirty tree in porcelain v1 has no "1 " prefix; it must not read as clean.
    git = {"commit": MAIN, "dirty": True, "status": " M src/x.py"}
    _run(runs / "v1", "r-v1", source={"git": git})
    _export(tmp_path, [runs])
    entry = _entry(tmp_path, "r-v1")
    assert entry["source"]["tracked_changes"] is None
    assert entry["formal_eligible"] is None
    assert entry["formal_reasons"] == ["git-status-format-unknown"]


def test_cli_rejects_ledger_options_without_export(tmp_path, capsys):
    runs = tmp_path / "runs"
    _run(runs / "a5", "cli2")
    assert main(["runs", "--root", str(runs), "--host-label", "mac"]) == 2
    assert "--export-ledger" in capsys.readouterr().err
    output = tmp_path / "ledger"
    args = ["runs", "--root", str(runs), "--export-ledger", str(output)]
    assert main([*args, "--host-label", "mac", "--summary"]) == 2
    assert "--summary" in capsys.readouterr().err
    assert not output.exists()


def test_only_the_host_that_ran_a_run_exports_it(tmp_path):
    runs = tmp_path / "runs"
    _run(runs / "here", "r-here")
    copy = _run(runs / "copy", "r-copy")
    plan = json.loads((copy / "plan.json").read_text())
    plan["facts"]["host"] = {"name": "budgetvm.example"}
    (copy / "plan.json").write_text(json.dumps(plan))
    _run(runs / "old", "r-old", meta=False)  # No recorded host: kept.

    counts = _export(tmp_path, [runs], local_host="m5-pro.local")
    assert counts["skipped_foreign"] == 1 and counts["entries"] == 2
    assert not (tmp_path / "ledger/runs/r-copy.json").exists()


def test_excluded_directories_are_skipped(tmp_path):
    runs = tmp_path / "runs"
    _run(runs / "server-copy" / "a5", "r-copied", meta=False)
    _run(runs / "local", "r-local")
    counts = _export(tmp_path, [runs], exclude=[runs / "server-copy"])
    assert counts["skipped_excluded"] == 1 and counts["entries"] == 1
    assert not (tmp_path / "ledger/runs/r-copied.json").exists()
