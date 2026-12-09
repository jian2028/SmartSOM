#!/bin/zsh
# 12/8 unattended watchdog for exp29 I-101-med on mini (Morris away with MBP).
# If the run stops because of the resource guard, wait 3 min and `smartsom retry` (resume_exp29.sh) again, max 6 times.
# Any other failure, or a successful end: stop and do nothing else. Never deletes; failed logs are renamed.
ROOT=$HOME/smartsom-pilot-x11; E=$ROOT/exp29; t=I-101-med; X=$E/runs/$t/experiment; n=0
log(){ echo "$(date "+%m/%d %T") $*" >> $E/autoresume_$t.log; }
log "watchdog start"
while true; do
  while pgrep -f "exp29/runs/$t/experiment" >/dev/null || pgrep -f "resume_exp29.sh .* $t" >/dev/null; do sleep 60; done
  sleep 10
  st=$(tail -1 $E/run_$t.resume.out)
  if echo "$st" | grep -q "RESUME END"; then log "run ended OK: $st"; exit 0; fi
  if grep -q "ResourceGuardExceeded" $E/$t.resume.out 2>/dev/null && [ $n -lt 6 ]; then
    n=$((n+1)); ts=$(date +%m%d_%H%M)
    log "resource guard stop ($(grep -o "resource guard at [^;]*" $E/$t.resume.out | tail -1)); retry $n/6 in 3 min"
    mv $E/$t.resume.out $E/_resume_auto${n}_failed_$ts.out; mv $E/run_$t.resume.out $E/_run_resume_auto${n}_$ts.out
    sleep 180
    nohup zsh $E/resume_exp29.sh $ROOT $t > $E/run_$t.resume.out 2>&1 &
    sleep 120
    pgrep -f "exp29/runs/$t/experiment" >/dev/null && log "retry $n started" || log "retry $n did not start"
    continue
  fi
  log "stopped for another reason or retries exhausted (n=$n): $st"; exit 1
done
