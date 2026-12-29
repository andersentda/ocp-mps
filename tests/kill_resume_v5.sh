#!/bin/bash
# usage: kill_resume_v5.sh N MODE   MODE = sweep (kill at 'BR cut 9') | contract (kill once b_contract.json exists)
N=$1; MODE=$2; S=/tmp/k5_s1,/tmp/k5_s2,/tmp/k5_s3; OUT=/tmp/k5_t$N
rm -rf /tmp/k5_s1 /tmp/k5_s2 /tmp/k5_s3 $OUT; mkdir -p $OUT/N$N && cp -r /tmp/v5/N$N/plan $OUT/N$N/
cd "$(dirname "$0")/.."
setsid python3 mps_big2.py $N --workers 2 --threads 1 --scratch $S --outdir $OUT > /tmp/k5_$MODE.a.log 2>&1 &
PID=$!
while kill -0 $PID 2>/dev/null; do
  if [ "$MODE" = sweep ]; then grep -qs "BR cut 9" /tmp/k5_s?/N$N/*/progress.log && { kill -9 -- -$PID; break; }
  else [ "$(ls /tmp/k5_s?/N$N/*/b_contract.json 2>/dev/null | wc -l)" -ge 1 ] && { sleep 0.3; kill -9 -- -$PID; break; }; fi
  sleep 0.05
done
sleep 1
echo "[$MODE] after kill: residues saved = $(ls $OUT/N$N/primes_mirror 2>/dev/null | grep -c txt)"
for d in /tmp/k5_s?/N$N/*/; do echo "  $(basename $d): L=$(cat $d/BL_done.json 2>/dev/null) R=$(cat $d/BR_done.json 2>/dev/null) C=$(cat $d/b_contract.json 2>/dev/null)"; done
python3 mps_big2.py $N --workers 2 --threads 1 --scratch $S --outdir $OUT > /tmp/k5_$MODE.b.log 2>&1
grep -E "matches|stable|divides" /tmp/k5_$MODE.b.log
echo "[$MODE] leftover scratch files: $(find /tmp/k5_s1 /tmp/k5_s2 /tmp/k5_s3 -type f 2>/dev/null | wc -l)"
