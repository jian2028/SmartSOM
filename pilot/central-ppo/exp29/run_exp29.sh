#!/bin/zsh
# exp29 (12/7): copy of exp26/run_exp26.sh for the MEDIUM map: make_exp source experiments/v2/medium/morris-101, PILOT_GLOBAL_WIDTH 4177 (from exp10 medium checkpoint context.0.weight), E, title differ.
# exp11s (12/6): same as run_exp11.sh for extra seeds; morris-10x configs differ only in seed (overridden by make_exp) and batch stage.
# Pilot exp11 = exp10 + entropy decay (fair baseline per Morris 12/4): NO rule teacher (no BC, no KL anchor), default reward
# (same as Jian), NO shaping, no CONWIP. Kept: #49 LR decay + target KL, PPO mode-entropy floor 0.5 (coef 0.1).
# Usage: run_exp10.sh ROOT EP EV CASES ARM SEED [TAGSUFFIX]   (FINAL=0 env skips the final 80-case eval)
ROOT=$1; EP=$2; EV=$3; CASES=$4; ARM=$5; s=$6; SUF=${7:-}
export PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH
cd ~/code/SmartSOM-pilot-3971175
E=$ROOT/exp29; T=$ROOT/tools; tag=$ARM-$s$SUF
for d in $E/$tag $E/runs/$tag $E/log/$tag $E/$tag.out; do
  [ -e $d ] && { echo "$(date +%T) REFUSE $tag: $d exists"; exit 2; }
done
.venv/bin/python $T/make_exp.py experiments/v2/medium/morris-101/experiment.yaml $E/$tag/experiment.yaml $s $EP $EV $CASES ${FINAL:-1} > /dev/null || exit 3
.venv/bin/python $T/set_alg.py $E/$tag/experiment.yaml $E/alg-$ARM.yaml || exit 3
grep -q "^  num_envs: 1$" $E/$tag/experiment.yaml && grep -q "^  processes: 0$" $E/$tag/experiment.yaml || exit 3
sed -i '' -e 's/^  num_envs: 1$/  num_envs: 4/' -e 's/^  processes: 0$/  processes: 4/' $E/$tag/experiment.yaml
isl=""; [ $ARM = I ] && isl="PILOT_ISLC=1"
echo "$(date +%T) TRAIN START $tag"
env PYTHONPATH=$ROOT/exp22/site7 PILOT_SITE5=$ROOT/exp19/site5/sitecustomize.py PILOT_GLOBAL_WIDTH=4177 PILOT_ACTOR_NORM=1 PILOT_SITE2=$ROOT/site2/sitecustomize.py PILOT_ADV_STATS=$E/adv/$tag $isl PILOT_TEACHER=none PILOT_BC_EPISODES=0 PILOT_KL0=0 PILOT_KL_FLOOR=0 \
  PILOT_ENT_DECAY=1 PILOT_MODE_ENT_FLOOR=0 PILOT_MODE_ENT_COEF=0 \
  SMARTSOM_PILOT=LOG SMARTSOM_PILOT_W=1000 SMARTSOM_PILOT_LOG=$E/log/$tag \
  .venv/bin/smartsom run $E/$tag/experiment.yaml --short-title "exp29 $tag" \
  --short-description "pilot exp29 MEDIUM: exp26 recipe (actor-norm, 4 episodes per update, mode floor off); fair baseline, no teacher/shaping" \
  --max-concurrent 1 --evaluation-processes 2 --evaluation-cpus 2 --wandb disabled \
  --tensorboard --output-root $E/runs/$tag --foreground --progress off > $E/$tag.out 2>&1
rc=$?
if [ $rc -ne 0 ] || grep -q "configuration error\|Traceback\|resource guard\|output already exists" $E/$tag.out; then
  echo "$(date +%T) TRAIN FAIL $tag rc=$rc"
else
  echo "$(date +%T) TRAIN END $tag rc=0"
fi
