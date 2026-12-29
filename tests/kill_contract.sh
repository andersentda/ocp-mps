#!/bin/bash
N=14; S=/tmp/kc_s1,/tmp/kc_s2,/tmp/kc_s3; OUT=/tmp/kc_t$N
cd "$(dirname "$0")/.."
setsid python3 mps_big2.py $N --workers 3 --threads 2 --scratch $S --outdir $OUT > /tmp/kc.a.log 2>&1 &
PID=$!
while kill -0 $PID 2>/dev/null; do
  n=$(ls /tmp/kc_s?/N$N/*/contract.json 2>/dev/null | wc -l)
  if [ "$n" -ge 2 ]; then sleep 0.5; kill -9 -- -$PID; break; fi
  sleep 0.05
done
sleep 1
echo "after kill: residues saved = $(ls $OUT/N$N/primes_mirror 2>/dev/null | grep -c txt)"
for d in /tmp/kc_s?/N$N/*/; do echo "  $d C=$(cat $d/contract.json 2>/dev/null) result=$(cat $d/result.json 2>/dev/null)"; done
echo "--- restart ---"
python3 mps_big2.py $N --workers 3 --threads 2 --scratch $S --outdir $OUT > /tmp/kc.b.log 2>&1
grep -E "matches|stable|divides" /tmp/kc.b.log
echo "leftover scratch files: $(find /tmp/kc_s1 /tmp/kc_s2 /tmp/kc_s3 -type f 2>/dev/null | wc -l)"
