"""Public reservation execution adapter; physics/policies share one implementation."""

import hashlib
import json
import shutil
import time
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

from smartsom.algorithms.base_policy import build_policy, evaluation_recipe
from smartsom.config.base_diagnostic import load_inputs
from smartsom.experiments import reservation_runtime as runtime
from smartsom.experiments.control import PauseRequested, StopRequested
from smartsom.telemetry.runtime import operation


def smoke(args):
    ex, factory, workload, options, paths = load_inputs(args.experiment)
    runtime.freeze(
        args.output, paths, "smoke", {"tick_budget_per_method": ex.run.smoke_ticks}
    )
    rows = []
    deadline = time.monotonic() + ex.run.seconds
    for method in ex.run.methods:
        current = evaluation_recipe(options, method)
        policy = build_policy(current, ex.run.seed)
        row, rewards, critic = runtime.episode(
            *ex.inputs_for("normal", factory, workload),
            current,
            policy,
            ex.run.seed,
            "normal",
            ex.drain_ticks,
            max_ticks=ex.run.smoke_ticks,
            wall_deadline=deadline,
            diagnostics=ex.run.diagnostics,
            metrics_level=ex.run.metrics,
            metric_interval=ex.run.metric_interval,
        )
        row["method"] = method
        if getattr(policy, "training", False):
            policy.update(
                rewards, terminal=row["status"] == "completed", final_critic=critic
            )
            policy.save(Path(args.output) / "last.pt")
            row["updates"] = policy.updates
            row["losses"] = policy.last_losses
        rows.append(row)
        runtime.write_json(
            Path(args.output) / "progress.json",
            {"status": "smoke", "methods_done": len(rows)},
        )
    runtime.write_json(
        Path(args.output) / "summary.json",
        {"kind": "bounded-smoke-not-convergence", "results": rows},
    )
    runtime.write_json(
        Path(args.output) / "progress.json",
        {"status": "completed", "methods_done": len(rows)},
    )


SCHEMA = "smartsom.reservation-plan/v1"


def load(root):
    root = Path(root).resolve()
    plan = json.loads((root / "plan.json").read_text())
    if plan["schema"] != SCHEMA:
        raise ValueError("not a reservation execution plan")
    source = runtime.source_identity()
    from smartsom.experiments.evidence import runtime_source_matches

    if not runtime_source_matches(plan["source"]["environment"], source["environment"]):
        raise ValueError("frozen runtime identity mismatch")
    if any(
        plan["source"][key] != source[key]
        for key in ("commit", "implementation_sha256")
    ):
        raise ValueError("frozen source identity mismatch")
    for name, digest in plan["files"].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError("frozen input identity mismatch")
    return plan


def allocate(plan, *, root=None, tracking_group=None):
    from datetime import UTC, datetime

    root = Path(root or plan.experiment.run.output)
    if root.exists():
        raise ValueError(f"output already exists: {root}")
    root.mkdir(parents=True)
    inputs = root / "inputs"
    inputs.mkdir()
    run_id = uuid4().hex
    source = next(
        Path(path) for name, path, _ in plan.source_files if name == "experiment"
    )
    short_name = source.parent.name if source.stem == "experiment" else source.stem
    meta_payload = plan.resolved_meta(fallback_title=short_name)
    group_prefix = meta_payload.get("short_title") or short_name
    from smartsom.config.run_meta import extract_facts

    facts = {**(plan.facts or extract_facts(plan)), "created_at": time.time()}
    tracking_group = (
        plan.experiment.tracking.group
        or tracking_group
        or (
            group_prefix
            + "-"
            + datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
            + "-"
            + run_id[:10]
        )
    )
    plan.materialize(inputs)
    package = Path(__file__).resolve().parents[1]
    package_prefix = len(str(package)) + 1
    for source_file in package.rglob("*"):
        if (
            source_file.is_file()
            and source_file.suffix in {".py", ".yaml", ".json"}
            and "__pycache__" not in source_file.parts
        ):
            target = root / "source/smartsom" / str(source_file)[package_prefix:]
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(source_file.read_bytes())
    for name in ("pyproject.toml", "uv.lock"):
        repository_file = package.parents[1] / name
        if repository_file.is_file():
            (root / "source" / name).write_bytes(repository_file.read_bytes())
    # Snapshot referenced evidence as well as authoring documents.
    for name in ("calibration", "checkpoint"):
        path = getattr(plan.experiment.run, name)
        if path:
            shutil.copyfile(
                path, inputs / (name + (".pt" if name == "checkpoint" else ".json"))
            )
            if name == "checkpoint" and Path(path).with_suffix(".pt.json").is_file():
                shutil.copyfile(
                    Path(path).with_suffix(".pt.json"), inputs / "checkpoint.pt.json"
                )
    root_prefix = len(str(root)) + 1
    runtime.write_json(
        root / "plan.json",
        {
            "schema": SCHEMA,
            "runtime_contract": "smartsom.current-runtime/v1",
            "run_id": run_id,
            "tracking_group": tracking_group,
            "experiment_short_name": short_name,
            "meta": meta_payload,
            "facts": facts,
            "scientific_sha256": plan.scientific_sha256,
            "source": runtime.source_identity(),
            "files": {
                str(p)[root_prefix:]: hashlib.sha256(p.read_bytes()).hexdigest()
                for archive in (inputs, root / "source")
                for p in archive.rglob("*")
                if p.is_file()
            },
        },
    )
    runtime.write_json(root / "batch.json", {"status": "allocated"})
    runtime.write_json(root / "authoring.json", plan.summary())
    runtime.write_json(
        root / "execution.json",
        {"settings": plan.operations, "origins": plan.origins, "history": []},
    )
    saved = json.loads((root / "plan.json").read_text())
    print(
        f"Run: {saved['run_id']}\nOutput: {root}\nMonitor: smartsom attach {root}",
        flush=True,
    )
    return root


@operation("reservation")
def run(plan):
    from smartsom.experiments.evidence import runtime_metadata

    with runtime_metadata():
        root = allocate(plan)
        if plan.experiment.launch.mode == "background":
            from smartsom.experiments.background import launch

            return launch(root)
        return execute_saved(root)


def arguments(root, *, trial_seed=None):
    prepared = load_inputs(root / "inputs/experiment.yaml")
    ex = prepared[0]
    settings = ex.run
    frozen = json.loads((root / "plan.json").read_text())
    meta, facts = frozen.get("meta"), frozen.get("facts")
    if trial_seed is not None and facts:
        from smartsom.config.run_meta import build_auto_summary, resolved_meta

        facts = {**facts, "seeds": {"selected": [trial_seed], "all": [trial_seed]}}
        meta = resolved_meta(
            meta,
            fallback_title=frozen.get("experiment_short_name"),
            auto_summary=build_auto_summary(facts),
        )
    return SimpleNamespace(
        experiment=root / "inputs/experiment.yaml",
        output=root,
        native=True,
        tracking_group=frozen.get("tracking_group"),
        experiment_short_name=frozen.get("experiment_short_name"),
        run_meta=meta,
        run_facts=facts,
        seed=settings.seed if trial_seed is None else trial_seed,
        seconds=settings.seconds,
        ticks=ex.train_ticks,
        calibration=root / "inputs/calibration.json" if settings.calibration else None,
        cases=settings.calibration_cases if settings.task == "calibrate" else None,
        max_drain=settings.max_drain,
        checkpoint=str(root / "inputs/checkpoint.pt") if settings.checkpoint else None,
        method=list(settings.methods),
        selection=settings.selection,
        split=settings.split,
        action_seeds=settings.action_seeds,
        _prepared_inputs=(prepared, runtime.prepared_identity(prepared[-1])),
    ), settings


def execute_saved(root, *, retry_once=False):
    from smartsom.experiments.resource_guard import ResourceGuardExceeded
    from smartsom.telemetry.runtime import bind

    root = Path(root).resolve()
    load(root)
    args, settings = arguments(root)
    experiment = args._prepared_inputs[0][0]
    experiment.validate_execution()
    bind(root)
    from smartsom.experiments.launch import check_resource_budget

    check_resource_budget(root, prepared=args._prepared_inputs)
    progress = root / "progress.json"
    if progress.exists():
        previous = json.loads(progress.read_text())
        if previous["status"] in (
            "completed",
            "wall_budget_reached",
            "recommended",
            "frozen",
        ) and not (
            settings.task == "train"
            and experiment.final_evaluation
            and not (root / experiment.test_directory / "completed.json").exists()
        ):
            return {"directory": str(root), **previous}
    if settings.tune != "off":
        from smartsom.experiments.reservation_tune import execute as tune

        runtime.write_json(progress, {"status": "running", "stage": "tuning"})
        try:
            return tune(root)
        except BaseException as exc:
            status = (
                "paused"
                if isinstance(exc, PauseRequested)
                else "stopped"
                if isinstance(exc, (StopRequested, KeyboardInterrupt, SystemExit))
                else "failed"
            )
            runtime.write_json(progress, {"status": status, "error": str(exc)})
            runtime.write_json(root / "batch.json", {"status": status})
            raise
    attempts_file = root / "attempts.json"
    attempts = json.loads(attempts_file.read_text()) if attempts_file.exists() else []
    while True:
        try:
            {
                "smoke": smoke,
                "calibrate": runtime.calibrate,
                "train": runtime.train,
                "evaluate": runtime.evaluate,
            }[settings.task](args)
            result = {"directory": str(root), **json.loads(progress.read_text())}
            runtime.write_json(root / "batch.json", result)
            return result
        except BaseException as exc:
            stopped = isinstance(exc, (StopRequested, KeyboardInterrupt, SystemExit))
            attempts.append(
                {
                    "time": time.time(),
                    "type": type(exc).__name__,
                    "message": str(exc),
                    "stopped": stopped,
                }
            )
            runtime.write_json(attempts_file, attempts)
            status = (
                "paused"
                if isinstance(exc, PauseRequested)
                else "stopped"
                if stopped
                else "failed"
            )
            runtime.write_json(progress, {"status": status})
            runtime.write_json(root / "batch.json", {"status": status})
            failures = sum(not item["stopped"] for item in attempts)
            if (
                stopped
                or retry_once
                or settings.task not in {"train", "evaluate", "calibrate"}
                or failures > settings.max_failures
                or isinstance(exc, (ValueError, AssertionError, ResourceGuardExceeded))
            ):
                raise
            # A new session restores the latest atomic complete-update generation.
            load(root)


@operation("reservation-resume")
def resume(root, *, background=False, retry_failed=False):
    from smartsom.experiments.background import _check_owner, launch

    root = Path(root).resolve()
    load(root)
    progress = root / "progress.json"
    if progress.exists() and json.loads(progress.read_text())["status"] in (
        "completed",
        "wall_budget_reached",
        "recommended",
        "frozen",
    ):
        return execute_saved(root)
    _check_owner(root)
    return (
        launch(root, resume=True, retry_failed=retry_failed)
        if background
        else execute_saved(root)
    )
