import sys, yaml, pathlib
src, dst, seed, episodes, every, cases, final = sys.argv[1:8]
seed, episodes, every, cases = int(seed), int(episodes), int(every), int(cases)
p = pathlib.Path(src).resolve()
d = yaml.safe_load(p.read_text())
for k in ("scenario", "algorithm"):
    d[k] = str((p.parent / d[k]).resolve())
d["train_seeds"] = [seed]
d["run"]["seed"] = seed  # standalone runs use run.seed; train_seeds only applies in research batches
d["train_episodes"] = episodes
d["checkpoint_every_episodes"] = every
d["periodic_evaluation_cases"] = cases
d["final_evaluation"] = final == "1"
d["evaluation"]["checkpoints"] = [{"episode": episodes, "modes": ["argmax"]}] if final == "1" else []
d["periodic_evaluation"]["milestones"] = list(range(every, episodes + 1, every))
d["tracking"]["mode"] = "offline"
out = pathlib.Path(dst); out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(yaml.safe_dump(d, sort_keys=False))
print(out)
