import sys, yaml
p, alg = sys.argv[1:3]
d = yaml.safe_load(open(p))
d["algorithm"] = alg
# pilot: 24 GiB host runs ~12 trainings; the default 8 GiB free-memory floor aborts them
d.setdefault("resources", {}).setdefault("guard", {})["min_host_available_gib"] = 3
yaml.safe_dump(d, open(p, "w"), sort_keys=False)
