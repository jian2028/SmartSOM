"""Collect a cross-machine reproducibility record and compare it with references.

Standard library only; it only reads run outputs. Usage from the repository root:

    uv run --no-sync python repro/collect.py m4-mini

writes runs/repro/results/m4-mini.json (ignored, so it never changes the checkout during a run) and prints a comparison against every file in
repro/reference/. With --out - the JSON goes to stdout and no comparison is
printed (used to stream the script to another host over ssh stdin).
"""

import argparse
import glob
import json
import os
import platform
import re
import subprocess
import sys

EPISODE_FIELDS = ("episode", "mean_tardiness", "observed_return", "decisions", "tick")
CASE_FIELDS = ("mean_tardiness", "unfinished", "makespan")
EXPECTED_SCIENTIFIC = "a61cab6afe31f075"


def chip():
    if sys.platform == "darwin":
        try:
            return subprocess.run(
                ["sysctl", "-n", "machdep.cpu.brand_string"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    try:
        with open("/proc/cpuinfo") as handle:
            for line in handle:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or None


def os_version():
    if sys.platform == "darwin":
        return "macOS " + platform.mac_ver()[0] + " " + platform.machine()
    return platform.platform()


def torch_info():
    try:
        import torch  # optional: present only inside the project environment
    except ImportError:
        return None, None
    return torch.__version__, torch.get_num_threads()


def seed_of(path, pattern):
    match = re.search(pattern, path)
    return match.group(1) if match else None


def read_cases(path):
    rows = {}
    with open(path) as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows[str(row["scenario_seed"])] = [row.get(k) for k in CASE_FIELDS]
    return dict(sorted(rows.items()))


def collect_train(root):
    seeds, digests = {}, {}
    for manifest in sorted(
        glob.glob(
            os.path.join(root, "**/trials/*/seed-*/manifest.json"), recursive=True
        )
    ):
        folder = os.path.dirname(manifest)
        seed = seed_of(folder, r"seed-(\d+)$")
        with open(manifest) as handle:
            data = json.load(handle)
        digests[seed] = {
            "scientific_sha256": data.get("scientific_sha256"),
            "implementation_sha256": data.get("source", {}).get(
                "implementation_sha256"
            ),
            "torch": data.get("source", {})
            .get("environment", {})
            .get("packages", {})
            .get("torch"),
        }
        rows = []
        episodes = os.path.join(folder, "episodes.jsonl")
        if os.path.exists(episodes):
            with open(episodes) as handle:
                for line in handle:
                    if line.strip():
                        row = json.loads(line)
                        rows.append([row.get(k) for k in EPISODE_FIELDS])
        seeds[seed] = rows
    return seeds, digests


def collect_cases(root, regime_level):
    """Map (regime or '', checkpoint seed) -> world -> [tardiness, unfinished, makespan]."""
    out = {}
    if not root:
        return out
    for path in sorted(glob.glob(os.path.join(root, "**/cases.jsonl"), recursive=True)):
        parts = path.split(os.sep)
        variant = parts[-3]
        seed = seed_of(variant, r"-s(\d+)") or seed_of(parts[-2], r"seed-(\d+)")
        regime = parts[-5] if regime_level else ""
        out.setdefault(regime, {})[seed] = read_cases(path)
    return out


def build(args):
    torch_version, threads = torch_info()
    train, digests = collect_train(args.train) if args.train else ({}, {})
    tests = collect_cases(args.tests, False).get("", {})
    transfer = collect_cases(args.transfer, True)
    fixture_all = collect_cases(args.fixture, False).get("", {})
    fixture = next(iter(fixture_all.values()), {})
    if torch_version is None:  # e.g. a system python3 streamed over ssh
        torch_version = next((d["torch"] for d in digests.values() if d["torch"]), None)
    return {
        "schema": "smartsom.repro-check/v1",
        "label": args.label,
        "chip": chip(),
        "os": os_version(),
        "python": platform.python_version(),
        "torch": torch_version,
        "torch_threads": threads,
        "cpu_count": os.cpu_count(),
        "digests": digests,
        "episode_fields": list(EPISODE_FIELDS),
        "case_fields": list(CASE_FIELDS),
        "train": train,
        "test": tests,
        "transfer": transfer,
        "fixture": fixture,
    }


def mean(values):
    values = [v for v in values if v is not None]
    return sum(values) / len(values) if values else None


def summary(worlds):
    if not worlds:
        return "-"
    tard = mean([row[0] for row in worlds.values()])
    undrained = sum(1 for row in worlds.values() if row[1])
    return f"{tard:8.2f} ({undrained:2d}u)"


def fmt(value):
    return f"{value:14.2f}" if value is not None else f"{'-':>14s}"


def compare(mine, ref, name):
    print(
        f"\n=== {mine['label']} vs {name} ({ref.get('chip')}, torch {ref.get('torch')})"
    )
    # (a) fixture evaluation
    a, b = mine["fixture"], ref["fixture"]
    common = sorted(set(a) & set(b))
    same = sum(1 for w in common if a[w][0] == b[w][0])
    print(
        f"(a) fixture: {same}/{len(common)} worlds bit-identical tardiness"
        + ("" if a else " (no fixture run found here)")
    )
    # (b) training rows
    for seed in sorted(set(mine["train"]) | set(ref["train"])):
        x, y = mine["train"].get(seed, []), ref["train"].get(seed, [])
        n = min(len(x), len(y))
        first = next((i for i in range(n) if x[i] != y[i]), None)
        if first is None:
            print(
                f"(b) seed {seed}: identical through {n} episodes (here {len(x)}, ref {len(y)})"
            )
        else:
            print(
                f"(b) seed {seed}: first different episode {x[first][0]}"
                f" (here {x[first][1:]}, ref {y[first][1:]})"
            )
    for seed, d in sorted(mine["digests"].items()):
        r = ref["digests"].get(seed, {})
        print(
            f"    seed {seed} scientific {'same' if d['scientific_sha256'] == r.get('scientific_sha256') else 'DIFFERENT'},"
            f" implementation {'same' if d['implementation_sha256'] == r.get('implementation_sha256') else 'DIFFERENT'}"
        )
    # (c) test and transfer tables, mean tardiness over worlds (u = undrained worlds)
    groups = [("test k2-agv6", mine["test"], ref["test"])]
    for regime in sorted(set(mine["transfer"]) | set(ref["transfer"])):
        groups.append(
            (regime, mine["transfer"].get(regime, {}), ref["transfer"].get(regime, {}))
        )
    print(f"(c) {'target':24s} {'seed':>5s} {'here':>14s} {'ref':>14s}")
    for title, x, y in groups:
        for seed in sorted(set(x) | set(y)):
            print(
                f"    {title:24s} {seed:>5s} {summary(x.get(seed)):>14s} {summary(y.get(seed)):>14s}"
            )
        mx = mean([mean([r[0] for r in w.values()]) for w in x.values()])
        my = mean([mean([r[0] for r in w.values()]) for w in y.values()])
        print(f"    {title:24s} {'mean':>5s} {fmt(mx)} {fmt(my)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("label")
    parser.add_argument("--runs", default="runs/repro")
    parser.add_argument("--train")
    parser.add_argument("--tests")
    parser.add_argument("--transfer")
    parser.add_argument("--fixture")
    parser.add_argument("--out", help="output path, or - for stdout")
    parser.add_argument("--reference-dir", default="repro/reference")
    args = parser.parse_args()
    for name, code in (
        ("train", "repro-k2d6w10s"),
        ("tests", "repro-k2d6w10s-tests"),
        ("transfer", "repro-k2d6w10sx"),
        ("fixture", "repro-k2d6w10s-fixture"),
    ):
        if getattr(args, name) is None:
            setattr(args, name, os.path.join(args.runs, code))
    record = build(args)
    if args.out == "-":
        json.dump(record, sys.stdout, separators=(",", ":"))
        return
    out = args.out or os.path.join(args.runs, "results", args.label + ".json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as handle:
        json.dump(record, handle, separators=(",", ":"))
    print(
        f"wrote {out}: chip {record['chip']}, torch {record['torch']} ({record['torch_threads']} threads)"
    )
    for seed, d in sorted(record["digests"].items()):
        # The seed enters the digest; only seed 101 has a fixed expected prefix.
        if seed != "101":
            flag = "compare with references below"
        elif (d["scientific_sha256"] or "").startswith(EXPECTED_SCIENTIFIC):
            flag = "ok"
        else:
            flag = "UNEXPECTED: inputs differ from the reference"
        print(
            f"seed {seed}: scientific_sha256 {d['scientific_sha256']} [{flag}], {len(record['train'][seed])} episodes"
        )
    for ref_path in sorted(glob.glob(os.path.join(args.reference_dir, "*.json"))):
        if os.path.abspath(ref_path) == os.path.abspath(out):
            continue
        with open(ref_path) as handle:
            compare(record, json.load(handle), os.path.basename(ref_path))


if __name__ == "__main__":
    main()
