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
# Reference point after step 1f: shorter work and a smaller fleet, so that machines
# and vehicles both matter. Steps 1a-1g keep the values they were run with.
POINT = {"work": 20, "agvs": 6, "due_scale": 1.5}  # due_scale: step 1h
# Floor chosen after step 1q, for the steps that follow it: two access points per
# machine buffer, above and below, and one-cell vertical aisles. Steps up to 1q
# name their own floors.
FLOOR = {"ports": "ud", "layout": "mixed"}
DUE_MIXTURE = ((0.2, 1.5, 2.5), (0.8, 2.0, 3.0))  # V3: (probability, low, high)

BASE_TICKS = 40.0
ORDERS = {"total": 100, "initial": 8}
# Routes of length 3-6 are equally likely; each operation's work is drawn around
# the base and rounded up to whole ticks, which adds half a tick on average.
MEAN_ORDER_WORK = 4.5 * (BASE_TICKS + 0.5)
DRAIN_TICKS = 5000  # generous calibration horizon, not a calibrated deadline
TRIP_TICKS = 10.0  # nominal loaded trip used only to scale due dates in step 1f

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


def _layouts():
    """Blocked cells that turn the open aisle grid into narrower aisles.

    The base floor has 2-wide vertical aisles at x = 1-2, 6-7 and 11-12 and
    cross aisles at rows 0, 2-3, 5-6, 8-9 and 11 (the first and last 1 wide).
    comb leaves one 1-wide cross aisle above each machine row. lanes also
    narrows the vertical aisles to one cell, keeping the port cells and the
    cells that join the central lane to the right-hand cross aisles. That leaves
    the corner entry and exit ports and one bottom cell as dead ends. loop is a
    lattice of one-cell lanes with no dead end: three vertical lanes (beside the
    entry strip, between the machine columns, beside the exit strip) and the
    cross lanes above each machine row and along the bottom. mixed keeps every
    cross aisle and narrows only the three vertical aisles to one cell (x = 1, 6
    and 12) where they pass a machine row. It blocks some of the access points
    beside the machine buffers and is meant for the "ud" ports, which drop them all.
    """
    interior = (3, 4, 5, 8, 9, 10)
    comb = {(x, y) for x in interior for y in (2, 5, 8, 11)}
    lanes = comb | {(x, y) for x in (1, 12) for y in range(1, 11)}
    lanes |= {(7, y) for y in (2, 5, 8, 11)}
    loop = {
        (x, y)
        for x in range(1, 13)
        for y in range(12)
        if x not in (1, 6, 12)
        and y not in (0, 3, 6, 9, 11)
        and not (x in interior and y in (1, 4, 7, 10))
    }
    mixed = {(x, y) for x in (2, 7, 11) for y in (1, 4, 7, 10)}
    return {
        "open": set(),
        "comb": comb,
        "lanes": lanes,
        "loop": loop,
        "mixed": mixed,
    }


LAYOUTS = _layouts()


def check_layout(name, factory):
    """Fail early if a layout cuts the floor or leaves a buffer without a port."""
    width, height = factory["grid"]["width"], factory["grid"]["height"]
    solid = {(c["x"], c["y"]) for c in factory["grid"]["blocked_cells"]}
    for buffer in factory["buffers"]:
        f = buffer["footprint"]
        solid |= {
            (f["x"] + i, f["y"] + j)
            for i in range(f["width"])
            for j in range(f["height"])
        }
    solid |= {
        (m["position"]["x"], m["position"]["y"]) for m in factory["machines"]["items"]
    }
    free = {(x, y) for x in range(width) for y in range(height)} - solid
    start = next(iter(free))
    seen, stack = {start}, [start]
    while stack:
        x, y = stack.pop()
        for cell in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
            if cell in free and cell not in seen:
                seen.add(cell)
                stack.append(cell)
    if seen != free:
        raise ValueError(f"layout {name} disconnects the floor")
    served = {p["bindings"][0]["target"]["buffer_id"] for p in factory["ports"]}
    missing = {b["buffer_id"] for b in factory["buffers"]} - served
    if missing:
        raise ValueError(f"layout {name} leaves no port for {sorted(missing)}")
    for item in factory["agvs"]["items"]:
        if (item["position"]["x"], item["position"]["y"]) not in free:
            raise ValueError(f"layout {name} blocks the start of {item['id']}")
    return len(free)


def scenario(k, agvs=10, ports=3, layout="open", io=2):
    data = yaml.safe_load((ROOT / "configs/scenarios/v3/small.yaml").read_text())
    jobs, factory = data["jobs"], data["factory"]
    jobs["orders"] = dict(ORDERS)
    jobs["arrivals"]["mean_interval_ticks"] = interval(CHOSEN["rho"], "normal")
    jobs["processing"]["base_ticks"] = dict.fromkeys(OPERATIONS, BASE_TICKS)
    name = f"k{k}" + ("" if agvs == 10 else f"-agv{agvs}")
    name += "" if ports == 3 else f"-p{ports}"
    name += "" if layout == "open" else f"-{layout}"
    name += "" if io == 2 else f"-io{io}"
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
    if ports == 1:
        # One access point per machine buffer, on the side away from the machine:
        # drop-off upstream of the pre buffer, pickup downstream of the post buffer.
        factory["ports"] = [
            port
            for port in factory["ports"]
            if port["port_id"].startswith(("input", "output"))
            or port["port_id"].endswith("_side")
        ]
    elif ports == 2:
        # Above the buffer and on its outer side: the pair the comb layout leaves.
        factory["ports"] = [
            port for port in factory["ports"] if not port["port_id"].endswith("_down")
        ]
    elif ports == "ud":
        # Above and below the buffer, one on each cross aisle beside its machine
        # row. The access point beside the buffer, away from its machine, goes.
        factory["ports"] = [
            port for port in factory["ports"] if not port["port_id"].endswith("_side")
        ]
    elif ports != 3:
        raise ValueError("ports per machine buffer must be 1, 2, 3 or 'ud'")
    if io != 2:
        # Entry and exit ports along the two side aisles instead of the two corners
        # of each: one mid-height port per side, or the corners plus one or two
        # more. The floor has no middle row, so the odd counts cannot be mirrored
        # top to bottom; the exit column mirrors the entry column under a half
        # turn of the floor. The rows assume the 14 x 12 reference floor.
        rows = {1: (5,), 3: (0, 5, 11), 4: (0, 4, 7, 11)}[io]
        taken = {
            (port["cell"]["x"], port["cell"]["y"])
            for port in factory["ports"]
            if not port["port_id"].startswith(("input", "output"))
        }
        rebuilt = []
        for buffer, x, ys in (
            ("input", 1, rows),
            ("output", 12, tuple(11 - y for y in reversed(rows))),
        ):
            template = next(
                port for port in factory["ports"] if port["port_id"] == f"{buffer}_0"
            )
            for index, y in enumerate(ys):
                if (x, y) in taken:
                    raise ValueError(f"{buffer} port at {(x, y)} is already a port")
                port = yaml.safe_load(yaml.safe_dump(template))
                port.update(
                    port_id=f"{buffer}_{index}",
                    name=f"{buffer}_{index}",
                    cell={"x": x, "y": y},
                )
                rebuilt.append(port)
        factory["ports"] = rebuilt + [
            port
            for port in factory["ports"]
            if not port["port_id"].startswith(("input", "output"))
        ]
    blocked = LAYOUTS[layout]
    if blocked:
        factory["grid"]["blocked_cells"] = [
            {"x": x, "y": y} for x, y in sorted(blocked)
        ]
        factory["ports"] = [
            port
            for port in factory["ports"]
            if (port["cell"]["x"], port["cell"]["y"]) not in blocked
        ]
        check_layout(name, factory)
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


def timescale_axes(base, condition, due_scale=None):
    """Shorten every processing-side time by base / BASE_TICKS; travel is unchanged.

    Work, the arrival interval, uptime and repair scale together, so load,
    availability and breakdowns per order stay fixed and only the transport share
    of an order grows. Due dates are multiples of work alone, so the multiplier is
    raised to keep the allowance per step proportional to work plus one nominal
    trip (TRIP_TICKS, a screening value rather than a calibrated one).
    """
    factor = base / BASE_TICKS
    work = 4.5 * (base + 0.5)
    due = (
        CHOSEN["due_scale"] * (base + TRIP_TICKS) / (BASE_TICKS + TRIP_TICKS) / factor
        if due_scale is None
        else due_scale
    )
    prefix = "scenario.factory.machines.defaults.breakdown"
    axes = {
        "scenario.jobs.processing.base_ticks": [dict.fromkeys(OPERATIONS, float(base))],
        "scenario.jobs.arrivals.mean_interval_ticks": [
            round(work / (8 * AVAILABILITY[condition] * CHOSEN["rho"]), 2)
        ],
        **due_axis(round(due, 3)),
    }
    if factor != 1.0:
        axes[f"{prefix}.repair"] = [
            {key: round(value * factor, 2) for key, value in REPAIR.items()}
        ]
        if condition != "normal":
            axes[f"{prefix}.intervals.{condition}"] = [
                {
                    key: round(value * factor, 2)
                    for key, value in uptime(AVAILABILITY[condition]).items()
                }
            ]
    return axes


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


def lookahead_rule():
    """The combined Rule with the downstream check; it may wait instead of loading."""
    source = ROOT / "configs/algorithms/v3/small/rule-combined.yaml"
    data = yaml.safe_load(source.read_text())
    policy = data["production"]["policies"]["rule"]
    policy["observation"]["target"] = (
        "smartsom.observations.rule_lookahead.create_observation"
    )
    policy["implementation"]["target"] = (
        "smartsom.policies.rule_lookahead.create_policy"
    )
    data["decision_protocol"]["dispatcher"]["pickup"]["allow_empty_wait"] = True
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

    write_yaml(
        ROOT / "configs/algorithms/v4/small/rule-lookahead.yaml", lookahead_rule()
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
    # 1f: transport share x fleet size. Shorter work at the same load doubles the
    # traffic, so the two are swept together in the middle and the hardest cell.
    for (k, condition), agvs in product(((4, "low"), (8, "medium")), AGV_SUBSETS):
        scene, data = scenario(k, agvs)
        write_yaml(ROOT / f"configs/scenarios/v4/small-{scene}.yaml", data)
        for base, entry in product((40, 20, 10), ("rule-combined", "rule-normal")):
            experiment(
                "1f-transport",
                f"k{k}-{condition}/work{base}-agv{agvs:02d}-{entry}",
                scene=scene,
                algorithm=f"v3/small/{POLICIES[entry]}",
                condition=condition,
                matrix={
                    **timescale_axes(base, condition),
                    **capacity_axes(CHOSEN["capacity"]),
                },
                seeds=50,
            )
    # 1g: at the candidate point of step 1f (work 20), check the two layout
    # parameters that are fixed rather than swept: buffer capacity and the number
    # of access points per machine buffer. The 3-port, capacity-4 baseline is the
    # matching 1f task.
    for (k, condition), agvs in product(((4, "low"), (8, "medium")), (6, 8)):
        scene, data = scenario(k, agvs, ports=1)
        write_yaml(ROOT / f"configs/scenarios/v4/small-{scene}.yaml", data)
        variants = {
            "cap2": (f"k{k}-agv{agvs}", 2),
            "cap8": (f"k{k}-agv{agvs}", 8),
            "port1": (scene, CHOSEN["capacity"]),
        }
        for (variant, (scene_, capacity)), entry in product(
            variants.items(), ("rule-combined", "rule-normal")
        ):
            experiment(
                "1g-access",
                f"k{k}-{condition}/agv{agvs:02d}-{variant}-{entry}",
                scene=scene_,
                algorithm=f"v3/small/{POLICIES[entry]}",
                condition=condition,
                matrix={**timescale_axes(20, condition), **capacity_axes(capacity)},
                seeds=50,
            )
    # 1h: step 1f moved the reference point to work 20 with 6 AGVs, where transport
    # takes a larger share of an order. Recalibrate due-date tightness there.
    point_scene, data = scenario(4, POINT["agvs"])
    write_yaml(ROOT / f"configs/scenarios/v4/small-{point_scene}.yaml", data)
    for scale, entry in product(
        (1.0, 1.2, 1.4, 1.6, 1.8), ("rule-combined", "rule-normal")
    ):
        experiment(
            "1h-due",
            f"due{int(scale * 100):03d}-{entry}",
            scene=point_scene,
            algorithm=f"v3/small/{POLICIES[entry]}",
            condition="low",
            matrix={
                **timescale_axes(POINT["work"], "low", due_scale=scale),
                **capacity_axes(CHOSEN["capacity"]),
            },
            seeds=50,
        )
    # 1i: the 4 x 3 map again at the reference point, with the fixed rules of
    # step 1d and the delivery rules of step 1d-routing in one panel.
    for k, condition in product(GROUPS, ("normal", "low", "medium")):
        scene, data = scenario(k, POINT["agvs"])
        write_yaml(ROOT / f"configs/scenarios/v4/small-{scene}.yaml", data)
        axes = {
            **timescale_axes(POINT["work"], condition, due_scale=POINT["due_scale"]),
            **capacity_axes(CHOSEN["capacity"]),
        }
        panel = {entry: f"v3/small/{name}" for entry, name in POLICIES.items()}
        fixed = [
            f"fixed-{sequencing.lower()}-{pickup.lower()}"
            for sequencing, pickup in product(SEQUENCING, PICKUP)
        ] + [f"route-{delivery.lower().replace('_', '-')}" for delivery in DELIVERY]
        for entry, algorithm in panel.items():
            experiment(
                "1i-map",
                f"k{k}-{condition}/{entry}",
                scene=scene,
                algorithm=algorithm,
                condition=condition,
                matrix=axes,
                seeds=50,
            )
        for name in fixed:
            experiment(
                "1i-map",
                f"k{k}-{condition}/{name}",
                scene=scene,
                algorithm=f"v4/small/{name}",
                condition=condition,
                matrix={**axes, **normal_only},
                seeds=50,
            )
    # 1j: the reference map again with the mover option that lets a ready vehicle
    # claim a port on which another vehicle is only resting. It removes the worlds
    # that ended with idle vehicles on both exit ports and changes the physical
    # trace of almost every other world, so it supersedes 1i rather than extends it.
    claim = {"algorithm.traffic.mover.params.claim_resting_ports": [True]}
    for k, condition in product(GROUPS, ("normal", "low", "medium")):
        scene = f"k{k}-agv{POINT['agvs']}"
        axes = {
            **timescale_axes(POINT["work"], condition, due_scale=POINT["due_scale"]),
            **capacity_axes(CHOSEN["capacity"]),
            **claim,
        }
        for entry, name in POLICIES.items():
            experiment(
                "1j-map",
                f"k{k}-{condition}/{entry}",
                scene=scene,
                algorithm=f"v3/small/{name}",
                condition=condition,
                matrix=axes,
                seeds=50,
            )
        for name in [
            f"fixed-{sequencing.lower()}-{pickup.lower()}"
            for sequencing, pickup in product(SEQUENCING, PICKUP)
        ] + [f"route-{delivery.lower().replace('_', '-')}" for delivery in DELIVERY]:
            experiment(
                "1j-map",
                f"k{k}-{condition}/{name}",
                scene=scene,
                algorithm=f"v4/small/{name}",
                condition=condition,
                matrix={**axes, **normal_only},
                seeds=50,
            )
    # 1k: does narrowing the aisles make traffic matter? Layout x fleet x access
    # points per buffer at the reference work length, 30 worlds for screening.
    for (k, condition), layout, agvs, ports in product(
        ((4, "low"), (8, "medium")), ("open", "comb", "lanes"), (4, 6, 8, 10), (3, 1)
    ):
        scene, data = scenario(k, agvs, ports=ports, layout=layout)
        write_yaml(ROOT / f"configs/scenarios/v4/small-{scene}.yaml", data)
        experiment(
            "1k-layout",
            f"k{k}-{condition}/{layout}-agv{agvs:02d}-p{ports}",
            scene=scene,
            algorithm="v3/small/rule-combined",
            condition=condition,
            matrix={
                **timescale_axes(
                    POINT["work"], condition, due_scale=POINT["due_scale"]
                ),
                **capacity_axes(CHOSEN["capacity"]),
                **claim,
            },
            seeds=30,
        )
    # 1l: can single-cell cross aisles carry the whole map, and do the number of
    # access points per machine buffer and of entry/exit ports matter? Combined
    # rule, 30 worlds. (a) open against comb in every cell at 6 and 8 vehicles;
    # (b) two access points per machine buffer on the open floor; (c) one, three or
    # four entry and exit ports on both floors. (b) and (c) use the middle and the
    # hardest cell at the reference fleet.
    variants = [
        (k, condition, layout, agvs, 3, 2)
        for (k, condition), layout, agvs in product(
            product(GROUPS, ("normal", "low", "medium")), ("open", "comb"), (6, 8)
        )
    ]
    for k, condition in ((4, "low"), (8, "medium")):
        variants.append((k, condition, "open", POINT["agvs"], 2, 2))
        variants += [
            (k, condition, layout, POINT["agvs"], 3, io)
            for layout, io in product(("open", "comb"), (1, 3, 4))
        ]
    for k, condition, layout, agvs, ports, io in variants:
        scene, data = scenario(k, agvs, ports=ports, layout=layout, io=io)
        write_yaml(ROOT / f"configs/scenarios/v4/small-{scene}.yaml", data)
        experiment(
            "1l-access",
            f"k{k}-{condition}/{layout}-agv{agvs:02d}-p{ports}-io{io}",
            scene=scene,
            algorithm="v3/small/rule-combined",
            condition=condition,
            matrix={
                **timescale_axes(
                    POINT["work"], condition, due_scale=POINT["due_scale"]
                ),
                **capacity_axes(CHOSEN["capacity"]),
                **claim,
            },
            seeds=30,
        )
        # 1m: the same worlds under the Rule that does not load a job with nowhere
        # to go. 1l's failures in the hardest cells end with every vehicle loaded.
        experiment(
            "1m-lookahead",
            f"k{k}-{condition}/{layout}-agv{agvs:02d}-p{ports}-io{io}",
            scene=scene,
            algorithm="v4/small/rule-lookahead",
            condition=condition,
            matrix={
                **timescale_axes(
                    POINT["work"], condition, due_scale=POINT["due_scale"]
                ),
                **capacity_axes(CHOSEN["capacity"]),
                **claim,
            },
            seeds=30,
        )
    # 1n: the published one-step traffic rule PIBT against the shared rule, under
    # the lookahead Rule at the reference fleet. (a) every cell on the open and the
    # comb floor; (b) in the middle and the hardest cell, the settings the shared
    # rule cannot drain: one access point per machine buffer, single-cell aisles
    # everywhere (lanes, which has dead ends, and loop, which has none), one entry
    # and one exit port, and two access points for contrast.
    # The shared-rule arms of (a), of one entry and exit port and of two access
    # points are step 1m.
    pibt = {
        "algorithm.traffic.mover.target": ["smartsom.traffic.pibt_mover.create_mover"]
    }
    arms = [
        (k, condition, layout, 3, 2, "pibt")
        for (k, condition), layout in product(
            product(GROUPS, ("normal", "low", "medium")), ("open", "comb")
        )
    ]
    for k, condition in ((4, "low"), (8, "medium")):
        for layout, ports in (
            ("open", 1),
            ("comb", 1),
            ("lanes", 3),
            ("lanes", 1),
            ("loop", 3),
        ):
            arms += [(k, condition, layout, ports, 2, m) for m in ("rule", "pibt")]
        arms += [
            (k, condition, layout, ports, io, "pibt")
            for layout, ports, io in (("open", 3, 1), ("comb", 3, 1), ("open", 2, 2))
        ]
    for k, condition, layout, ports, io, mover in arms:
        scene, data = scenario(k, POINT["agvs"], ports=ports, layout=layout, io=io)
        write_yaml(ROOT / f"configs/scenarios/v4/small-{scene}.yaml", data)
        experiment(
            "1n-pibt",
            f"k{k}-{condition}/{layout}-agv{POINT['agvs']:02d}-p{ports}-io{io}-{mover}",
            scene=scene,
            algorithm="v4/small/rule-lookahead",
            condition=condition,
            matrix={
                **timescale_axes(
                    POINT["work"], condition, due_scale=POINT["due_scale"]
                ),
                **capacity_axes(CHOSEN["capacity"]),
                **(pibt if mover == "pibt" else claim),
            },
            seeds=30,
        )
    # 1o: two access points per machine buffer, one above and one below, under
    # PIBT and the lookahead Rule at the reference fleet, in every cell: on the
    # open floor (vertical aisles two cells wide) and on the mixed floor (vertical
    # aisles one cell wide); the cross aisles are the same on both. The
    # three-access-point open floor under PIBT is step 1n.
    for (k, condition), layout in product(
        product(GROUPS, ("normal", "low", "medium")), ("open", "mixed")
    ):
        scene, data = scenario(k, POINT["agvs"], ports="ud", layout=layout)
        write_yaml(ROOT / f"configs/scenarios/v4/small-{scene}.yaml", data)
        experiment(
            "1o-updown",
            f"k{k}-{condition}/{layout}-agv{POINT['agvs']:02d}-pud-io2-pibt",
            scene=scene,
            algorithm="v4/small/rule-lookahead",
            condition=condition,
            matrix={
                **timescale_axes(
                    POINT["work"], condition, due_scale=POINT["due_scale"]
                ),
                **capacity_axes(CHOSEN["capacity"]),
                **pibt,
            },
            seeds=30,
        )
    # 1p: does the effect of the vertical-aisle width in step 1o depend on the
    # fleet? The same two floors and settings with 4, 8 and 10 vehicles; the
    # 6-vehicle arms are step 1o.
    for (k, condition), layout, agvs in product(
        product(GROUPS, ("normal", "low", "medium")), ("open", "mixed"), (4, 8, 10)
    ):
        scene, data = scenario(k, agvs, ports="ud", layout=layout)
        write_yaml(ROOT / f"configs/scenarios/v4/small-{scene}.yaml", data)
        experiment(
            "1p-fleet",
            f"k{k}-{condition}/{layout}-agv{agvs:02d}-pud-io2-pibt",
            scene=scene,
            algorithm="v4/small/rule-lookahead",
            condition=condition,
            matrix={
                **timescale_axes(
                    POINT["work"], condition, due_scale=POINT["due_scale"]
                ),
                **capacity_axes(CHOSEN["capacity"]),
                **pibt,
            },
            seeds=30,
        )

    # 1q: the same floors and fleets without vehicle interference (ADR 0087), the
    # transport model of a travel-time matrix. Compared per world with the PIBT
    # entries of 1o and 1p it measures what the real road adds.
    def mover_axes(mover):
        """Matrix axes of a traffic arm: pibt, free or free-early."""
        if mover == "pibt":
            return pibt
        return {
            "algorithm.traffic.mover.target": [
                "smartsom.traffic.free_mover.create_mover"
            ],
            **(
                {"algorithm.traffic.mover.params.approach_early": [True]}
                if mover == "free-early"
                else {}
            ),
        }

    for (k, condition), layout, agvs, mover in product(
        product(GROUPS, ("normal", "low", "medium")),
        ("open", "mixed"),
        (4, 6, 8, 10),
        ("free", "free-early"),
    ):
        scene, data = scenario(k, agvs, ports="ud", layout=layout)
        write_yaml(ROOT / f"configs/scenarios/v4/small-{scene}.yaml", data)
        experiment(
            "1q-matrix",
            f"k{k}-{condition}/{layout}-agv{agvs:02d}-pud-io2-{mover}",
            scene=scene,
            algorithm="v4/small/rule-lookahead",
            condition=condition,
            matrix={
                **timescale_axes(
                    POINT["work"], condition, due_scale=POINT["due_scale"]
                ),
                **capacity_axes(CHOSEN["capacity"]),
                **mover_axes(mover),
            },
            seeds=30,
        )
    # 1r: on the chosen floor under PIBT, the combined Rule and the random rule
    # policy at every fleet; the lookahead Rule's entries are those of 1o and 1p.
    # Decides the rule baseline and shows the headroom between the rules.
    cells = tuple(product(GROUPS, ("normal", "low", "medium")))
    for (k, condition), agvs, entry in product(
        cells, (4, 6, 8, 10), ("rule-combined", "random")
    ):
        scene, data = scenario(k, agvs, **FLOOR)
        write_yaml(ROOT / f"configs/scenarios/v4/small-{scene}.yaml", data)
        experiment(
            "1r-rules",
            f"k{k}-{condition}/{FLOOR['layout']}-agv{agvs:02d}-pud-io2-pibt-{entry}",
            scene=scene,
            algorithm=f"v3/small/{POLICIES[entry]}",
            condition=condition,
            matrix={
                **timescale_axes(
                    POINT["work"], condition, due_scale=POINT["due_scale"]
                ),
                **capacity_axes(CHOSEN["capacity"]),
                **pibt,
            },
            seeds=30,
        )
    # 1s: one or four entry and exit ports on the chosen floor at the reference
    # fleet; two is the 1o entry.
    for (k, condition), io in product(cells, (1, 4)):
        scene, data = scenario(k, POINT["agvs"], io=io, **FLOOR)
        write_yaml(ROOT / f"configs/scenarios/v4/small-{scene}.yaml", data)
        experiment(
            "1s-io",
            f"k{k}-{condition}/{FLOOR['layout']}-agv{POINT['agvs']:02d}-pud-io{io}-pibt",
            scene=scene,
            algorithm="v4/small/rule-lookahead",
            condition=condition,
            matrix={
                **timescale_axes(
                    POINT["work"], condition, due_scale=POINT["due_scale"]
                ),
                **capacity_axes(CHOSEN["capacity"]),
                **pibt,
            },
            seeds=30,
        )
    # 1t: step 1q's comparison on the chosen floor again with 100 worlds per task
    # (the first 30 are those of 1q), at 4 and 6 AGVs.
    # 1u: the same with one entry and one exit port, the usual single load/unload
    # station. Does the road still differ from the travel-time matrix there?
    for (step, io, seeds), (k, condition), agvs, mover in product(
        (("1t-confirm", 2, 100), ("1u-io1-matrix", 1, 30)),
        cells,
        (4, 6),
        ("pibt", "free", "free-early"),
    ):
        scene, data = scenario(k, agvs, io=io, **FLOOR)
        write_yaml(ROOT / f"configs/scenarios/v4/small-{scene}.yaml", data)
        experiment(
            step,
            f"k{k}-{condition}/{FLOOR['layout']}-agv{agvs:02d}-pud-io{io}-{mover}",
            scene=scene,
            algorithm="v4/small/rule-lookahead",
            condition=condition,
            matrix={
                **timescale_axes(
                    POINT["work"], condition, due_scale=POINT["due_scale"]
                ),
                **capacity_axes(CHOSEN["capacity"]),
                **mover_axes(mover),
            },
            seeds=seeds,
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
