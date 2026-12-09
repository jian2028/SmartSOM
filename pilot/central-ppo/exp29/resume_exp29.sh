#!/bin/zsh
# exp29 resume (12/7): smartsom retry on the experiment dir with the exp29 env (medium width 4177); execution.json guard max_worker_rss_gib raised 8 -> 14 with Morris approval (operational only).
ROOT=$1; tag=$2
export PATH=/opt/homebrew/bin:$HOME/.local/bin:$PATH
cd ~/code/SmartSOM-pilot-3971175
E=$ROOT/exp29
echo "$(date +%T) RESUME START $tag"
env PYTHONPATH=$ROOT/exp22/site7 PILOT_SITE5=$ROOT/exp19/site5/sitecustomize.py PILOT_GLOBAL_WIDTH=4177 PILOT_ACTOR_NORM=1 PILOT_SITE2=$ROOT/site2/sitecustomize.py PILOT_ADV_STATS=$E/adv/$tag PILOT_ISLC=1 PILOT_TEACHER=none PILOT_BC_EPISODES=0 PILOT_KL0=0 PILOT_KL_FLOOR=0 \
  PILOT_ENT_DECAY=1 PILOT_MODE_ENT_FLOOR=0 PILOT_MODE_ENT_COEF=0 \
  SMARTSOM_PILOT=LOG SMARTSOM_PILOT_W=1000 SMARTSOM_PILOT_LOG=$E/log/$tag \
  .venv/bin/smartsom retry $E/runs/$tag/experiment \
  --max-concurrent 1 --evaluation-processes 2 --evaluation-cpus 2 --wandb disabled \
  --tensorboard --foreground --progress off > $E/$tag.resume.out 2>&1
rc=$?
if [ $rc -ne 0 ] || grep -q "configuration error\|Traceback\|resource guard\|output already exists" $E/$tag.resume.out; then echo "$(date +%T) RESUME FAIL $tag rc=$rc"; else echo "$(date +%T) RESUME END $tag rc=0"; fi
