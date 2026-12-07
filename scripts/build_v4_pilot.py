"""Generate the V4 learning pilot on the chosen floor.

A development pilot, not a campaign: it asks whether the existing V3 learners
train at all on the V4 scenario, what a run costs, and how the network variants
compare. Every task trains on one cell (one K and one fault condition) and is
tested on the first worlds of that cell's rule experiments, so learned and rule
policies can be compared per world.
"""

import sys
from itertools import product
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_v4_calibration import (  # noqa: E402
    CHOSEN,
    DRAIN_TICKS,
    FLOOR,
    POINT,
    ROOT,
    capacity_axes,
    scenario,
    timescale_axes,
    write_yaml,
)

CELLS = ((4, "low"), (8, "medium"))
EPISODES = 3000
VALIDATE_EVERY = 100
# V3 set the epsilon decay for 300-order episodes; V4 episodes have 100 orders.
DECAY_SCALE = 100 / 300
PIBT = "smartsom.traffic.pibt_mover.create_mover"
DQN = "algorithm.production.policies.dqn"
LEARNED_BY_RULE = (
    "pre.accept",
    "pre.service",
    "post.accept",
    "post.service",
    "input.accept",
    "input.service",
)
FREE = "smartsom.traffic.free_mover.create_mover"
PPO = "smartsom.learning.ppo.create_learner"
# Replay and exploration settings of the Double DQN recipe that PPO has no use for.
DQN_ONLY = (
    "update_every",
    "update_amount",
    "updates_per_transition",
    "warmup_transitions",
    "exploration",
    "epsilon_final",
    "epsilon_decay_transitions",
)
# name: (algorithm file, training seeds, matrix axes that differ from the default)
ARMS = {
    "base-shared": ("v3/small/base-ddqn", (101, 102), {}),
    "base-independent": ("v3/small/base-independent-ddqn", (101,), {}),
    "isl-attention-shared": ("v3/small/isl-ddqn", (101, 102), {}),
    "isl-concat-shared": ("v3/small/isl-concat-ddqn", (101,), {}),
    # Only the machines and the dispatcher learn. Buffers and the entry are
    # decided by the lookahead Rule, which here chooses among the picks of the
    # rule menu: the rule action space applies to every role.
    "md-shared": ("v4/small/md-ddqn", (101, 102), {}),
    # The same with the Rule's roles on the direct action space, so the Rule sees
    # every legal candidate of a buffer or entry decision.
    "md-rule-shared": ("v4/small/md-rule-ddqn", (101, 102), {}),
    # md-rule-shared under the travel-time-matrix control instead of the road, in
    # training, validation and test; a separate evaluate task tests its
    # checkpoint on the road.
    "md-rule-matrix-shared": (
        "v4/small/md-rule-ddqn",
        (101, 102),
        {
            "algorithm.traffic.mover.target": [FREE],
            "algorithm.traffic.mover.params.approach_early": [True],
        },
    ),
    # md-rule-shared with the reward's elapsed-time term off: the reward is then
    # the cost J the tests report.
    "md-rule-j-shared": (
        "v4/small/md-rule-ddqn",
        (101, 102),
        {"algorithm.reward.params.makespan_weight": [0.0]},
    ),
    # md-rule-j-shared with the reward 20 times larger. Without the elapsed-time
    # term an episode's reward sums to about -0.1 (the default about -2), while the
    # drain-deadline penalty stays at 10 to 20.
    "md-rule-j50-shared": (
        "v4/small/md-rule-ddqn",
        (101, 102),
        {
            "algorithm.reward.params.makespan_weight": [0.0],
            "algorithm.reward.params.scale": [50.0],
        },
    ),
    # Diagnostics added after the first pilot: under the default reward the mean
    # Q-value drifted for all 3000 episodes, and the J-only reward learned stably
    # but slowly. The discount applies per tick; 0.999 is a horizon of about 1000
    # ticks, half an episode. The update ratio is the gradient steps per transition
    # (default 2 / 256).
    "md-rule-g999-shared": (
        "v4/small/md-rule-ddqn",
        (101, 102),
        {f"{DQN}.learner.params.gamma": [0.999]},
    ),
    "md-rule-j-g999-shared": (
        "v4/small/md-rule-ddqn",
        (101, 102),
        {
            "algorithm.reward.params.makespan_weight": [0.0],
            f"{DQN}.learner.params.gamma": [0.999],
        },
    ),
    "md-rule-j-rr8-shared": (
        "v4/small/md-rule-ddqn",
        (101, 102),
        {
            "algorithm.reward.params.makespan_weight": [0.0],
            f"{DQN}.learner.params.updates_per_transition": [8 / 256],
        },
    ),
    "md-rule-j-g999-rr8-shared": (
        "v4/small/md-rule-ddqn",
        (101, 102),
        {
            "algorithm.reward.params.makespan_weight": [0.0],
            f"{DQN}.learner.params.gamma": [0.999],
            f"{DQN}.learner.params.updates_per_transition": [8 / 256],
        },
    ),
    # Only the machines learn (sequencing rule and processing mode); the
    # dispatcher follows the lookahead Rule as well. Added after the ceiling check:
    # every fixed dispatcher rule of the menu is far behind the Rule's dispatcher,
    # while the machine menu is not. The Rule's own machine logic is then a
    # reachable reference for the learner.
    "m-rule-j-shared": (
        "v4/small/m-rule-ddqn",
        (101, 102),
        {"algorithm.reward.params.makespan_weight": [0.0]},
    ),
    "m-rule-j-g999-rr8-shared": (
        "v4/small/m-rule-ddqn",
        (101, 102),
        {
            "algorithm.reward.params.makespan_weight": [0.0],
            f"{DQN}.learner.params.gamma": [0.999],
            f"{DQN}.learner.params.updates_per_transition": [8 / 256],
        },
    ),
    # The dispatcher's menus also offer the lookahead Rule's own choice (`LOOKAHEAD`),
    # so a policy that always picks it dispatches as the Rule does.
    "md-rule-la-shared": ("v4/small/md-rule-la-ddqn", (101, 102), {}),
    "md-rule-la-j-shared": (
        "v4/small/md-rule-la-ddqn",
        (101, 102),
        {"algorithm.reward.params.makespan_weight": [0.0]},
    ),
    "md-rule-la-j-g999-rr8-shared": (
        "v4/small/md-rule-la-ddqn",
        (101, 102),
        {
            "algorithm.reward.params.makespan_weight": [0.0],
            f"{DQN}.learner.params.gamma": [0.999],
            f"{DQN}.learner.params.updates_per_transition": [8 / 256],
        },
    ),
    # Added after the first new-menu runs: under the default reward the policy picks
    # `LOOKAHEAD` for pickups early and matches the Rule, then drifts away with the
    # Q-values (discount 1.0). Discount 0.999 stopped that drift on the old menu.
    "md-rule-la-g999-shared": (
        "v4/small/md-rule-la-ddqn",
        (101, 102),
        {f"{DQN}.learner.params.gamma": [0.999]},
    ),
    # The same with one network per agent instead of one per role.
    "md-rule-la-g999-independent": (
        "v4/small/md-rule-la-independent-ddqn",
        (101, 102),
        {f"{DQN}.learner.params.gamma": [0.999]},
    ),
    # Added after the new-menu runs finished: the default reward's best checkpoints
    # beat the Rule on makespan + J and lose on J (they machine in the fast mode),
    # and the J-only reward was still improving at episode 3000 in the K = 8 cell.
    # Is J-only merely slow? One arm with the reward 20 times larger, one twice as long.
    "md-rule-la-j50-shared": (
        "v4/small/md-rule-la-ddqn",
        (101, 102),
        {
            "algorithm.reward.params.makespan_weight": [0.0],
            "algorithm.reward.params.scale": [50.0],
        },
    ),
    "md-rule-la-j-6000-shared": (
        "v4/small/md-rule-la-ddqn",
        (101, 102),
        {"algorithm.reward.params.makespan_weight": [0.0]},
    ),
}
# PPO on the same menu, observation, network and J-only reward as
# `md-rule-la-j-shared`: is the decay after the early peak a Double DQN matter?
ARMS["md-rule-la-j-ppo-shared"] = (
    "v4/small/md-rule-la-ppo",
    (101, 102),
    {"algorithm.reward.params.makespan_weight": [0.0]},
)
# The V3 recipe gives PPO 12 gradient steps per 1000 decisions (3 epochs, batches of
# 256) on episode returns; after 60 episodes the policy was still uniform. This arm
# uses the common PPO settings instead: 10 epochs, batches of 64, GAE(0.95).
ARMS["md-rule-la-j-ppo-std-shared"] = (
    "v4/small/md-rule-la-ppo",
    (101, 102),
    {
        "algorithm.reward.params.makespan_weight": [0.0],
        f"{DQN}.learner.params.epochs": [10],
        f"{DQN}.learner.params.batch_size": [64],
        f"{DQN}.learner.params.return_estimator": ["gae"],
        f"{DQN}.learner.params.gae_lambda": [0.95],
    },
)
# The same PPO settings under the default reward (makespan + J), next to
# `md-rule-la-shared`: algorithm x reward is then a full 2 x 2.
ARMS["md-rule-la-ppo-std-shared"] = (
    "v4/small/md-rule-la-ppo",
    (101, 102),
    {
        name: values
        for name, values in ARMS["md-rule-la-j-ppo-std-shared"][2].items()
        if name != "algorithm.reward.params.makespan_weight"
    },
)
# Why Double DQN gets worse after its early peak: a third of the step size, and a
# replay buffer of about 70 episodes instead of about 7 (an episode has about 1500
# transitions; the recipe keeps 10000). Under the default reward and under J only.
for _tag, _reward in (
    ("", {}),
    ("-j", {"algorithm.reward.params.makespan_weight": [0.0]}),
):
    ARMS[f"md-rule-la{_tag}-lr1e4-shared"] = (
        "v4/small/md-rule-la-ddqn",
        (101, 102),
        {**_reward, f"{DQN}.learner.params.learning_rate": [0.0001]},
    )
    ARMS[f"md-rule-la{_tag}-rb100k-shared"] = (
        "v4/small/md-rule-la-ddqn",
        (101, 102),
        {**_reward, f"{DQN}.learner.params.replay_capacity": [100000]},
    )
# Is the pickup decision learnable on its own? Only it is learned; the machines and
# the delivery decision draw uniformly from their menus. Default reward, Double DQN
# and the `std` PPO settings, next to `md-rule-la-shared` and
# `md-rule-la-ppo-std-shared`. References without training: `pilot-ablation`.
ARMS["p-rand-la-shared"] = ("v4/small/p-rand-la-ddqn", (101, 102), {})
ARMS["p-rand-la-ppo-std-shared"] = (
    "v4/small/p-rand-la-ppo",
    (101, 102),
    ARMS["md-rule-la-ppo-std-shared"][2],
)
# Does training on longer episodes carry over? Policies trained on 100 orders do not
# transfer to 300-order worlds (pilot-o300). The best arm so far, trained on 300
# orders for a third of the episodes: about the same number of transitions.
ARMS["md-rule-la-ppo-std-o300-shared"] = (
    "v4/small/md-rule-la-ppo",
    (101, 102),
    {**ARMS["md-rule-la-ppo-std-shared"][2], "scenario.jobs.orders.total": [300]},
)
# Three more training seeds for the algorithm x reward comparison, written to
# experiments/v4/pilot-seeds.
SEED_ARMS = (
    "md-rule-la-shared",
    "md-rule-la-j-shared",
    "md-rule-la-ppo-std-shared",
    "md-rule-la-j-ppo-std-shared",
)
MORE_SEEDS = (103, 104, 105)
# Training episodes of the arms that do not use EPISODES.
ARM_EPISODES = {
    "md-rule-la-j-6000-shared": 6000,
    "md-rule-la-ppo-std-o300-shared": 1000,
}
# Its two-episode smoke run would duplicate another arm's.
NO_SMOKE = ("md-rule-la-j-6000-shared",)
# Ceiling check: constant policies in the learner's action space. Rules that
# cannot be a decision's only rule are left out.
CEILING_RULES = {
    "machine.process": ("EDD", "SPT", "MDD", "SLACK", "SRPT", "CR", "FIFO"),
    "dispatcher.pickup": ("NPF", "EDSF", "LPCL"),
    "dispatcher.delivery": ("NDF", "LDCL", "EVR_D"),
}


DISPATCHER = ("dispatcher.pickup", "dispatcher.delivery")
# Which decision carries the result. Each learned decision is either on its good
# fixed choice (the dispatcher on the menu rule LOOKAHEAD, the machines on the
# lookahead Rule) or drawn uniformly from its menu; the listed ones are drawn. No
# training, the learner's world with all processing modes, 30 test worlds.
ABLATION = {
    "pickla-rest-random": ("machine.process", "dispatcher.delivery"),
    "machine-random": ("machine.process",),
    "delivery-random": ("dispatcher.delivery",),
    "pickup-random": ("dispatcher.pickup",),
    "all-random": ("machine.process", *DISPATCHER),
}
LOOKAHEAD = "v4_LOOKAHEAD"


def md_algorithm(direct, points=LEARNED_BY_RULE, source="base-ddqn"):
    """A V3 learner with every buffer and entry decision bound to the lookahead Rule.

    With ``direct`` those roles keep their physical candidates; otherwise the Rule
    chooses among the candidates the rule menu picked. ``points`` are the decisions
    given to the Rule. ``source`` is the V3 algorithm file: `base-ddqn` has one
    network per role, `base-independent-ddqn` one per agent.
    """
    base = yaml.safe_load(
        (ROOT / f"configs/algorithms/v3/small/{source}.yaml").read_text()
    )
    rule = yaml.safe_load(
        (ROOT / "configs/algorithms/v4/small/rule-lookahead.yaml").read_text()
    )
    base["production"]["bindings"] = dict.fromkeys(points, "rule")
    base["production"]["policies"]["rule"] = rule["production"]["policies"]["rule"]
    if direct:
        actions = base["action_representation"]
        actions["roles"] = dict.fromkeys(
            sorted({point.split(".")[0] for point in points}), "direct"
        )
        for point in points:
            del actions["rules"][point]
        # A custom rule has to be listed for some decision.
        used = {name for names in actions["rules"].values() for name in names}
        actions["custom_rules"] = {
            name: spec for name, spec in actions["custom_rules"].items() if name in used
        }
    return base


def decay_axes(algorithm):
    data = yaml.safe_load((ROOT / f"configs/algorithms/{algorithm}.yaml").read_text())
    policy = data["production"]["policies"]["dqn"]
    if policy["learner"]["target"] == PPO:
        return {}  # no exploration schedule
    axes = {
        f"{DQN}.learner.params.epsilon_decay_transitions": [
            round(
                policy["learner"]["params"]["epsilon_decay_transitions"] * DECAY_SCALE
            )
        ]
    }
    for role, params in policy["role_params"].items():
        axes[f"{DQN}.role_params.{role}.epsilon_decay_transitions"] = [
            round(params["epsilon_decay_transitions"] * DECAY_SCALE)
        ]
    return axes


def experiment(
    root, entry, *, scene, algorithm, condition, seeds, episodes, every, axes
):
    source = ROOT / "experiments/v3/small/base-shared/experiment.yaml"
    data = yaml.safe_load(source.read_text())
    target = ROOT / root / entry / "experiment.yaml"
    up = "../" * len(target.parent.relative_to(ROOT).parts)
    milestones = list(range(every, episodes + 1, every))
    data.update(
        scenario=f"{up}configs/scenarios/v4/small-{scene}.yaml",
        algorithm=f"{up}configs/algorithms/{algorithm}.yaml",
        train_seeds=list(seeds),
        train_episodes=episodes,
        checkpoint_every_episodes=every,
        training_conditions=[condition],
        drain_ticks=DRAIN_TICKS,
        test={"seeds": 30, "conditions": [condition]},
    )
    data["evaluation"]["checkpoints"] = [{"episode": episodes, "modes": ["argmax"]}]
    data["validation"].update(milestones=milestones, seeds=20, conditions=[condition])
    data["tracking"].update(group="v4-pilot", variant=entry)
    data["matrix"] = {
        **timescale_axes(POINT["work"], condition, due_scale=POINT["due_scale"]),
        **capacity_axes(CHOSEN["capacity"]),
        "algorithm.traffic.mover.target": [PIBT],
        **decay_axes(algorithm),
        **axes,
    }
    write_yaml(
        target,
        data,
        "# V4 learning pilot (development); generated by scripts/build_v4_pilot.py.\n",
    )


def menu_algorithm(source="base-ddqn"):
    """md-rule-ddqn whose dispatcher menus also offer the lookahead Rule's choice."""
    data = md_algorithm(True, source=source)
    actions = data["action_representation"]
    for point in DISPATCHER:
        actions["rules"][point].append(LOOKAHEAD)
    actions["custom_rules"][LOOKAHEAD] = {
        "target": "smartsom.representations.v4.rules.create_lookahead"
    }
    # Outside the V2 catalog: its candidates carry an all-zero rule code.
    observation = data["production"]["policies"]["dqn"]["observation"]
    observation["params"]["extension_rule"] = LOOKAHEAD
    return data


def ppo_algorithm():
    """md-rule-la-ddqn with the native PPO learner in place of Double DQN.

    Observation, network, menus, reward and decision protocol are unchanged; the
    network gets its value head from the learner. The learner keeps the values the
    V3 recipe carries for PPO (learning rate, epochs, batch size, clip, entropy) and
    updates after complete episodes, as the maintained `base-ppo.yaml` does. The
    policy keeps its key `dqn`, so matrix paths written for the other arms apply.
    """
    data = menu_algorithm()
    policy = data["production"]["policies"]["dqn"]
    policy["learner"]["target"] = PPO
    params = policy["learner"]["params"]
    for name in DQN_ONLY:
        del params[name]
    params["update_trigger"] = "episode"
    policy["role_params"] = {}
    return data


def random_policy():
    """The policy that draws uniformly from a decision's rule menu."""
    random = yaml.safe_load(
        (ROOT / "configs/algorithms/v3/small/base-random.yaml").read_text()
    )
    return random["production"]["policies"]["random"]


def pickup_only(data):
    """A menu learner that learns the pickup decision only.

    The machines and the delivery decision keep their menus and draw from them
    uniformly; the dispatcher's network sees the same observation as before.
    """
    production = data["production"]
    production["policies"]["random"] = random_policy()
    for point in ("machine.process", "dispatcher.delivery"):
        production["bindings"][point] = "random"
    return data


def ablation_algorithm(drawn):
    """md-rule-la-ddqn without a learner: the decisions in ``drawn`` are random."""
    data = menu_algorithm()
    actions = data["action_representation"]
    production = data["production"]
    for point in CEILING_RULES:
        if point in drawn:
            continue
        if point in DISPATCHER:
            actions["rules"][point] = [LOOKAHEAD]
        else:
            production["bindings"][point] = "rule"
            actions["roles"][point.split(".")[0]] = "direct"
            del actions["rules"][point]
    del production["policies"]["dqn"]
    production["policies"]["random"] = random_policy()
    production["default"] = "random"
    used = {name for names in actions["rules"].values() for name in names}
    actions["custom_rules"] = {
        name: spec for name, spec in actions["custom_rules"].items() if name in used
    }
    return data


def ceiling_algorithm(rules, *, empty_wait=False):
    """md-rule-ddqn with one fixed rule for each learned decision.

    The random policy with a single rule per decision is deterministic once the
    world offers a single processing mode. Everything else (the Rule's roles, the
    decision protocol) is what the learner of `md-rule-shared` faces. A learned
    decision missing from ``rules`` goes to the lookahead Rule as well, on the
    direct action space; ``empty_wait`` then gives the dispatcher the Rule's own
    protocol.
    """
    data = menu_algorithm()
    for point in (p for p in CEILING_RULES if p not in rules):
        data["production"]["bindings"][point] = "rule"
        data["action_representation"]["roles"][point.split(".")[0]] = "direct"
        del data["action_representation"]["rules"][point]
    data["decision_protocol"]["dispatcher"]["pickup"]["allow_empty_wait"] = empty_wait
    random = yaml.safe_load(
        (ROOT / "configs/algorithms/v3/small/base-random.yaml").read_text()
    )
    production = data["production"]
    del production["policies"]["dqn"]
    production["policies"]["random"] = random["production"]["policies"]["random"]
    production["default"] = "random"
    actions = data["action_representation"]
    for point, rule in rules.items():
        actions["rules"][point] = [LOOKAHEAD if rule == "LOOKAHEAD" else f"v2_{rule}"]
    used = {name for names in actions["rules"].values() for name in names}
    actions["custom_rules"] = {
        name: spec for name, spec in actions["custom_rules"].items() if name in used
    }
    return data


def ceiling_experiment(entry, *, scene, algorithm, condition, mode, root="ceiling"):
    """Evaluate-only on the 30 test worlds, in a world with one processing mode.

    Only `normal` can be authored: the Base contract requires a normal reference
    mode with time scale 1 on every machine. With ``mode`` None the world keeps
    all its modes, as in training.
    """
    data = yaml.safe_load(
        (ROOT / "experiments/v3/small/rule-combined/experiment.yaml").read_text()
    )
    target = ROOT / f"experiments/v4/pilot-{root}" / entry / "experiment.yaml"
    up = "../" * len(target.parent.relative_to(ROOT).parts)
    factory = yaml.safe_load(
        (ROOT / f"configs/scenarios/v4/small-{scene}.yaml").read_text()
    )["factory"]
    modes = factory["machines"]["defaults"]["quality_modes"]
    data.update(
        scenario=f"{up}configs/scenarios/v4/small-{scene}.yaml",
        algorithm=f"{up}configs/algorithms/{algorithm}.yaml",
        training_conditions=[condition],
        test={"seeds": 30, "conditions": [condition]},
        validation={"milestones": [], "selection": "last", "modes": ["argmax"]},
        drain_ticks=DRAIN_TICKS,
    )
    data["tracking"].update(group=f"v4-pilot-{root}", variant=entry)
    data["matrix"] = {
        **timescale_axes(POINT["work"], condition, due_scale=POINT["due_scale"]),
        **capacity_axes(CHOSEN["capacity"]),
        "algorithm.traffic.mover.target": [PIBT],
    }
    if mode is not None:
        data["matrix"]["scenario.factory.machines.defaults.quality_modes"] = [
            [m for m in modes if m["quality_mode_id"] == mode]
        ]
    write_yaml(
        target,
        data,
        f"# V4 {root} check (development); generated by scripts/build_v4_pilot.py.\n",
    )


def ceiling():
    combos = list(product(*CEILING_RULES.values()))
    for combo in combos:
        name = "ceiling-" + "-".join(rule.lower().replace("_", "") for rule in combo)
        write_yaml(
            ROOT / f"configs/algorithms/v4/small/{name}.yaml",
            ceiling_algorithm(dict(zip(CEILING_RULES, combo, strict=True))),
            "# Fixed rules in the learner's action space; buffers and entry follow the"
            " lookahead Rule.\n# Generated by scripts/build_v4_pilot.py.\n",
        )
    # Which role's menu falls short: one role on its fixed menu rule, the other
    # on the lookahead Rule (the dispatcher with and without waiting empty).
    split = {}
    machine, pickup, delivery = CEILING_RULES
    for rule in CEILING_RULES[machine]:
        for wait in (False, True):
            name = f"{rule.lower()}-rule{'wait' if wait else ''}"
            split[name] = ceiling_algorithm({machine: rule}, empty_wait=wait)
    for rules in product(CEILING_RULES[pickup], CEILING_RULES[delivery]):
        name = "rule-" + "-".join(rule.lower().replace("_", "") for rule in rules)
        split[name] = ceiling_algorithm(
            dict(zip((pickup, delivery), rules, strict=True))
        )
    # The same split with the dispatcher on the menu rule `LOOKAHEAD`: with both of
    # its decisions on it, the outcome has to equal `<rule>-rule` world by world.
    for rule in CEILING_RULES[machine]:
        name = f"{rule.lower()}-lookahead-lookahead"
        split[name] = ceiling_algorithm(
            {machine: rule, pickup: "LOOKAHEAD", delivery: "LOOKAHEAD"}
        )
    for rules in (("LOOKAHEAD", "NDF"), ("LOOKAHEAD", "EVR_D"), ("NPF", "LOOKAHEAD")):
        name = "cr-" + "-".join(rule.lower().replace("_", "") for rule in rules)
        split[name] = ceiling_algorithm(
            dict(zip(CEILING_RULES, ("CR", *rules), strict=True))
        )
    for name, data in split.items():
        write_yaml(
            ROOT / f"configs/algorithms/v4/small/ceiling-{name}.yaml",
            data,
            "# One role on a fixed menu rule, the other on the lookahead Rule.\n"
            "# Generated by scripts/build_v4_pilot.py.\n",
        )
    for (k, condition), mode in product(CELLS, ("normal",)):
        scene, _ = scenario(k, POINT["agvs"], **FLOOR)
        common = {"scene": scene, "condition": condition, "mode": mode}
        cell = f"k{k}-{condition}"
        for name in split:
            ceiling_experiment(
                f"{cell}/{name}-{mode}",
                algorithm=f"v4/small/ceiling-{name}",
                **common,
            )
        # The lookahead Rule itself in the same single-mode world.
        ceiling_experiment(
            f"{cell}/rule-lookahead-{mode}",
            algorithm="v4/small/rule-lookahead",
            **common,
        )
        for combo in combos:
            name = "-".join(rule.lower().replace("_", "") for rule in combo)
            ceiling_experiment(
                f"{cell}/{name}-{mode}",
                algorithm=f"v4/small/ceiling-{name}",
                **common,
            )


def build():
    for name, direct, points in (
        ("md-ddqn", False, LEARNED_BY_RULE),
        ("md-rule-ddqn", True, LEARNED_BY_RULE),
        ("m-rule-ddqn", True, LEARNED_BY_RULE + DISPATCHER),
        ("md-rule-la-ddqn", None, "base-ddqn"),
        ("md-rule-la-independent-ddqn", None, "base-independent-ddqn"),
    ):
        write_yaml(
            ROOT / f"configs/algorithms/v4/small/{name}.yaml",
            menu_algorithm(points) if direct is None else md_algorithm(direct, points),
            "# Machines and dispatcher learn; buffers and entry follow the lookahead"
            " Rule.\n# Generated by scripts/build_v4_pilot.py.\n",
        )
    write_yaml(
        ROOT / "configs/algorithms/v4/small/md-rule-la-ppo.yaml",
        ppo_algorithm(),
        "# md-rule-la-ddqn with the native PPO learner.\n"
        "# Generated by scripts/build_v4_pilot.py.\n",
    )
    for name, data in (
        ("p-rand-la-ddqn", pickup_only(menu_algorithm())),
        ("p-rand-la-ppo", pickup_only(ppo_algorithm())),
    ):
        write_yaml(
            ROOT / f"configs/algorithms/v4/small/{name}.yaml",
            data,
            "# Only the pickup decision learns; machines and delivery draw from their"
            " menus.\n# Generated by scripts/build_v4_pilot.py.\n",
        )
    for name, drawn in ABLATION.items():
        write_yaml(
            ROOT / f"configs/algorithms/v4/small/ablation-{name}.yaml",
            ablation_algorithm(drawn),
            "# No learner: the listed decisions draw from their menus, the others are"
            " on the lookahead choice.\n# Generated by scripts/build_v4_pilot.py.\n",
        )
        for k, condition in CELLS:
            scene, _ = scenario(k, POINT["agvs"], **FLOOR)
            ceiling_experiment(
                f"k{k}-{condition}/{name}",
                scene=scene,
                algorithm=f"v4/small/ablation-{name}",
                condition=condition,
                mode=None,
                root="ablation",
            )
    for (k, condition), (arm, (algorithm, seeds, axes)) in product(CELLS, ARMS.items()):
        # The scenario file itself is written by build_v4_calibration.py (step 1o).
        scene, _ = scenario(k, POINT["agvs"], **FLOOR)
        common = {
            "scene": scene,
            "algorithm": algorithm,
            "condition": condition,
            "axes": axes,
        }
        experiment(
            "experiments/v4/pilot",
            f"k{k}-{condition}/{arm}",
            seeds=seeds,
            episodes=ARM_EPISODES.get(arm, EPISODES),
            every=VALIDATE_EVERY,
            **common,
        )
        if arm in SEED_ARMS:
            experiment(
                "experiments/v4/pilot-seeds",
                f"k{k}-{condition}/{arm}",
                seeds=MORE_SEEDS,
                episodes=EPISODES,
                every=VALIDATE_EVERY,
                **common,
            )
        if arm in NO_SMOKE:
            continue
        # Two episodes with one validation: checks the path and measures speed.
        experiment(
            "experiments/v4/pilot-smoke",
            f"k{k}-{condition}/{arm}",
            seeds=seeds[:1],
            episodes=2,
            every=2,
            **common,
        )
    ceiling()


if __name__ == "__main__":
    build()
