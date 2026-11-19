"""Build the V4 rule-only scenario calibration (Test 1) from the V3 Small geometry.

Nothing here trains a policy. Steps 1a-1e are sequential: each later step reads
the values chosen from the earlier step's results in ``CHOSEN``. Edit ``CHOSEN``
and rerun this script after each step; provisional values are not findings.
"""

import math
from itertools import product
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
OPERATIONS = "ABCDEFGH"

# Provisional until the named step has been run and read.
CHOSEN = {
    "rho": 0.85,  # step 1a
    "agvs": 10,  # step 1b
    "capacity": 4,  # step 1c
    "due_scale": 1.5,  # step 1a-due; multiplies both due-date multiplier ranges
}
DUE_MIXTURE = ((0.2, 1.5, 2.5), (0.8, 2.0, 3.0))  # V3: (probability, low, high)

BASE_TICKS = 40.0
ORDERS = {"total": 100, "initial": 8}
# Routes of length 3-6 are equally likely; each operation's work is drawn around
# the base and rounded up to whole ticks, which adds half a tick on average.
MEAN_ORDER_WORK = 4.5 * (BASE_TICKS + 0.5)
DRAIN_TICKS = 5000  # generous calibration horizon, not a calibrated deadline

# Machine-type group of machine_00..machine_07 for K equal-sized capability types.
# The grid is two columns by four rows; groups are interleaved so that no type is
# confined to one column or one end of the floor.
GROUPS = {
    1: (0, 0, 0, 0, 0, 0, 0, 0),
    2: (0, 1, 1, 0, 0, 1, 1, 0),
    4: (0, 1, 2, 3, 1, 0, 3, 2),
    8: (0, 1, 2, 3, 4, 5, 6, 7),
}

# Fault condition used for each target availability. `normal` disables faults.
AVAILABILITY = {"normal": 1.0, "low": 0.95, "medium": 0.88, "high": 0.80}
REPAIR = {"scale": 60.0, "lower": 10.0, "upper": 180.0}

# Initial AGV positions kept for the reduced fleets of step 1b.
AGV_SUBSETS = {
    3: (0, 4, 8),
    4: (0, 2, 5, 9),
    5: (0, 2, 4, 5, 9),
    6: (0, 2, 4, 5, 7, 8),
    8: (0, 2, 3, 4, 5, 7, 8, 9),
    10: tuple(range(10)),
}

SEQUENCING = ("EDD", "SPT", "SLACK", "CR")
# HPOF scores only non-empty Post buffers, so it cannot be the sole pickup rule.
PICKUP = ("NPF", "EDSF", "LPCL")
# Delivery (machine choice) rules besides NDF that can be the sole rule. LPWF, LPOF,
# SPTD, LPTD, LRMF and STPT score only machine destinations, so alone they fail on
# deliveries to the exit; EVR_D votes over NDF, LPWF, LPOF and LDCL.
DELIVERY = ("LDCL", "EVR_D")
POLICIES = {
    "rule-combined": "rule-combined",
    "rule-normal": "rule",
    "rule-fast": "rule-fast",
    "rule-slow": "rule-slow",
    "random": "base-random",
}


def truncated_mean(scale, lower, upper):
    """Mean of an exponential with this scale conditioned on [lower, upper]."""
    a, b = math.exp(-lower / scale), math.exp(-upper / scale)
    return scale + (lower * a - upper * b) / (a - b)


def uptime(availability):
    """Interval distribution (lower = scale/10, upper = 3*scale) for a target."""
    target = truncated_mean(**REPAIR) * availability / (1 - availability)
    scale = round(target / truncated_mean(1.0, 0.1, 3.0))
    return {
        "scale": float(scale),
        "lower": float(round(scale / 10)),
        "upper": float(3 * scale),
    }


def interval(rho, condition, machines=8):
    """Mean interarrival that holds machine utilisation at rho under this condition."""
    return round(MEAN_ORDER_WORK / (machines * AVAILABILITY[condition] * rho), 2)


def scenario(k, agvs=10):
    data = yaml.safe_load((ROOT / "configs/scenarios/v3/small.yaml").read_text())
    jobs, factory = data["jobs"], data["factory"]
    jobs["orders"] = dict(ORDERS)
    jobs["arrivals"]["mean_interval_ticks"] = interval(CHOSEN["rho"], "normal")
    jobs["processing"]["base_ticks"] = dict.fromkeys(OPERATIONS, BASE_TICKS)
    name = f"k{k}" + ("" if agvs == 10 else f"-agv{agvs}")
    factory["factory_id"] = "v4_small_" + name.replace("-", "_")
    factory["name"] = f"V4 small {name}"
    width = len(OPERATIONS) // k
    for machine, group in zip(factory["machines"]["items"], GROUPS[k], strict=True):
        machine["operations"] = list(OPERATIONS[group * width : (group + 1) * width])
    breakdown = factory["machines"]["defaults"]["breakdown"]
    breakdown["intervals"] = {
        condition: uptime(AVAILABILITY[condition])
        for condition in ("low", "medium", "high")
    }
    breakdown["repair"] = dict(REPAIR)
    items = factory["agvs"]["items"]
    factory["agvs"]["items"] = [items[i] for i in AGV_SUBSETS[agvs]]
    return name, data


def write_yaml(path, data, comment=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    text = comment + yaml.safe_dump(data, sort_keys=False)
    # Leave unchanged files untouched so regeneration is safe during a run.
    if not path.exists() or path.read_text() != text:
        path.write_text(text)


def experiment(step, entry, *, scene, algorithm, condition, matrix, seeds):
    """One evaluate-only recipe; every scientific deviation is a matrix override."""
    source = ROOT / "experiments/v3/small/rule-combined/experiment.yaml"
    data = yaml.safe_load(source.read_text())
    target = ROOT / "experiments/v4/calibration" / step / entry / "experiment.yaml"
    up = "../" * len(target.parent.relative_to(ROOT).parts)
    data["scenario"] = f"{up}configs/scenarios/v4/small-{scene}.yaml"
    data["algorithm"] = f"{up}configs/algorithms/{algorithm}.yaml"
    data["training_conditions"] = [condition]
    data["test"] = {"seeds": seeds, "conditions": [condition]}
    data["validation"] = {"milestones": [], "selection": "last", "modes": ["argmax"]}
    data["drain_ticks"] = DRAIN_TICKS
    data["tracking"].update(group=f"v4-calibration-{step}", variant=entry)
    data["matrix"] = matrix
    write_yaml(
        target,
        data,
        "# V4 Test 1 rule-only calibration; generated by scripts/build_v4_calibration.py.\n",
    )


def capacity_axes(capacity):
    base = "scenario.factory.buffer_defaults"
    return {
        f"{base}.machine_pre.storage.capacity": [capacity],
        f"{base}.machine_post.storage.capacity": [capacity],
    }


def arrival_axis(condition, rho=None):
    values = [rho] if rho is not None else [CHOSEN["rho"]]
    return {
        "scenario.jobs.arrivals.mean_interval_ticks": [
            interval(value, condition) for value in values
        ]
    }


def due_axis(scale=None):
    scale = CHOSEN["due_scale"] if scale is None else scale
    if scale == 1.0:
        return {}
    mixture = [
        [p, round(low * scale, 3), round(high * scale, 3)]
        for p, low, high in DUE_MIXTURE
    ]
    return {"scenario.jobs.due_dates.mixture": [mixture]}


def fixed_rules(sequencing, pickup, delivery="NDF"):
    """The random rule policy restricted to one rule per decision is deterministic."""
    source = ROOT / "configs/algorithms/v3/small/base-random.yaml"
    data = yaml.safe_load(source.read_text())
    actions = data["action_representation"]
    for key, rules in actions["rules"].items():
        actions["rules"][key] = rules[:1]
    actions["rules"]["machine.process"] = [f"v2_{sequencing}"]
    actions["rules"]["dispatcher.pickup"] = [f"v2_{pickup}"]
    actions["rules"]["dispatcher.delivery"] = [f"v2_{delivery}"]
    active = {rule for rules in actions["rules"].values() for rule in rules}
    actions["custom_rules"] = {
        rule: spec for rule, spec in actions["custom_rules"].items() if rule in active
    }
    return data


def build():
    scenes = {}
    for k in GROUPS:
        name, data = scenario(k, CHOSEN["agvs"])
        scenes[k] = name
        write_yaml(ROOT / f"configs/scenarios/v4/small-{name}.yaml", data)
    fleets = {}
    for agvs in AGV_SUBSETS:
        fleets[agvs], data = scenario(4, agvs)
        write_yaml(ROOT / f"configs/scenarios/v4/small-{fleets[agvs]}.yaml", data)
    for sequencing, pickup in product(SEQUENCING, PICKUP):
        write_yaml(
            ROOT
            / "configs/algorithms/v4/small"
            / f"fixed-{sequencing.lower()}-{pickup.lower()}.yaml",
            fixed_rules(sequencing, pickup),
        )

    combined = "v3/small/rule-combined"
    # 1a: load sweep in the middle cell; the five loads are one matrix axis.
    experiment(
        "1a-load",
        "k4-low",
        scene=scenes[4],
        algorithm=combined,
        condition="low",
        matrix={
            "scenario.jobs.arrivals.mean_interval_ticks": [
                interval(rho, "low") for rho in (0.70, 0.80, 0.85, 0.90, 0.95)
            ],
            **capacity_axes(4),
        },
        seeds=20,
    )
    # 1a-due: load alone cannot move on-time delivery into the target band, so
    # sweep due-date tightness at the chosen load. Normal-mode Rule separates the
    # slack that the combined Rule deliberately spends on slow processing.
    for scale, entry in product(
        (1.0, 1.25, 1.5, 2.0), ("rule-combined", "rule-normal")
    ):
        experiment(
            "1a-due",
            f"due{int(scale * 100):03d}-{entry}",
            scene=scenes[4],
            algorithm=f"v3/small/{POLICIES[entry]}",
            condition="low",
            matrix={**arrival_axis("low"), **capacity_axes(4), **due_axis(scale)},
            seeds=20,
        )
    # 1b: is the binding resource the machines or the vehicles?
    for agvs in AGV_SUBSETS:
        experiment(
            "1b-agvs" if agvs >= 6 else "1b-agvs-small",
            f"agv{agvs:02d}",
            scene=fleets[agvs],
            algorithm=combined,
            condition="low",
            matrix={**arrival_axis("low"), **capacity_axes(4), **due_axis()},
            seeds=20,
        )
    # 1c: buffer capacity in the middle cell and the hardest cell.
    for capacity, (label, condition) in product(
        (2, 4, 6, 8), (("middle", "low"), ("hard", "medium"))
    ):
        experiment(
            "1c-buffer",
            f"{label}-cap{capacity}",
            scene=scenes[4] if label == "middle" else scenes[8],
            algorithm=combined,
            condition=condition,
            matrix={
                **arrival_axis(condition),
                **capacity_axes(capacity),
                **due_axis(),
            },
            seeds=20,
        )
    # 1d: 4 x 3 map, breakdown-only volatility. Fixed-rule runs use a normal-mode
    # world so that the random policy has exactly one action per decision.
    normal_only = {
        "scenario.factory.machines.defaults.quality_modes": [
            [{"quality_mode_id": "normal", "time_scale": "1", "error_rate": "0.018"}]
        ]
    }
    # The fleet is far from binding at 10 AGVs (step 1b), so the same map is also
    # authored for a 4-AGV fleet; which fleet the paper uses is still open.
    maps = {"1d-map": scenes}
    if CHOSEN["agvs"] != 4:
        maps["1d-map-agv4"] = {}
        for k in GROUPS:
            maps["1d-map-agv4"][k], data = scenario(k, 4)
            write_yaml(
                ROOT / f"configs/scenarios/v4/small-{maps['1d-map-agv4'][k]}.yaml", data
            )
    for (step, scenes_), k, condition in product(
        maps.items(), GROUPS, ("normal", "low", "medium")
    ):
        cell = f"k{k}-{condition}"
        axes = {
            **arrival_axis(condition),
            **capacity_axes(CHOSEN["capacity"]),
            **due_axis(),
        }
        for entry, algorithm in POLICIES.items():
            experiment(
                step,
                f"{cell}/{entry}",
                scene=scenes_[k],
                algorithm=f"v3/small/{algorithm}",
                condition=condition,
                matrix=axes,
                seeds=50,
            )
        for sequencing, pickup in product(SEQUENCING, PICKUP):
            name = f"fixed-{sequencing.lower()}-{pickup.lower()}"
            experiment(
                step,
                f"{cell}/{name}",
                scene=scenes_[k],
                algorithm=f"v4/small/{name}",
                condition=condition,
                matrix={**axes, **normal_only},
                seeds=50,
            )
    # 1d-routing: the fixed rules above deliver to the nearest eligible machine
    # (NDF) and collapse when operations have many eligible machines. Sweep the
    # delivery rule with the best sequencing and pickup rules of the map held fixed.
    for delivery in DELIVERY:
        name = f"route-{delivery.lower().replace('_', '-')}"
        write_yaml(
            ROOT / f"configs/algorithms/v4/small/{name}.yaml",
            fixed_rules("CR", "NPF", delivery),
        )
        for k, condition in product(GROUPS, ("normal", "low", "medium")):
            experiment(
                "1d-routing",
                f"k{k}-{condition}/{name}",
                scene=scenes[k],
                algorithm=f"v4/small/{name}",
                condition=condition,
                matrix={
                    **arrival_axis(condition),
                    **capacity_axes(CHOSEN["capacity"]),
                    **due_axis(),
                    **normal_only,
                },
                seeds=50,
            )
    # 1e: does the rule ranking survive doubling the order count?
    for orders, entry in product(
        (100, 200), ("rule-combined", "rule-normal", "random")
    ):
        experiment(
            "1e-orders",
            f"orders{orders}-{entry}",
            scene=scenes[4],
            algorithm=f"v3/small/{POLICIES[entry]}",
            condition="low",
            matrix={
                **arrival_axis("low"),
                **capacity_axes(CHOSEN["capacity"]),
                "scenario.jobs.orders.total": [orders],
                **due_axis(),
            },
            seeds=20,
        )


if __name__ == "__main__":
    build()
