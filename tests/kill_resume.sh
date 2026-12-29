#!/bin/bash
# usage: kill_resume.sh N PATTERN   -- kill the whole run (SIGKILL) as soon as any prime's progress.log matches PATTERN
N=$1; PAT=$2; S=/tmp/kr_sA,/tmp/kr_sB; OUT=/tmp/kr_t$N
cd "$(dirname "$0")/.."
setsid python3 mps_big2.py $N --workers 3 --threads 2 --scratch $S --outdir $OUT > /tmp/kr_$N.a.log 2>&1 &
PID=$!
while kill -0 $PID 2>/dev/null; do
  if grep -qsE "$PAT" /tmp/kr_sA/N$N/*/progress.log /tmp/kr_sB/N$N/*/progress.log; then kill -9 -- -$PID; break; fi
  sleep 0.1
done
sleep 1
echo "after kill: residues saved = $(ls $OUT/N$N/primes_mirror 2>/dev/null | grep -c txt)"
for f in /tmp/kr_s?/N$N/*/progress.log; do d=$(dirname $f); echo "  $(basename $d): last='$(tail -1 $f | cut -c21-)' L=$(cat $d/L_done.json 2>/dev/null) R=$(cat $d/R_done.json 2>/dev/null) C=$(cat $d/contract.json 2>/dev/null)"; done
echo "--- restart ---"
python3 mps_big2.py $N --workers 3 --threads 2 --scratch $S --outdir $OUT > /tmp/kr_$N.b.log 2>&1
grep -E "matches|stable|divides" /tmp/kr_$N.b.log
echo "leftover scratch files: $(find /tmp/kr_sA /tmp/kr_sB -type f | wc -l)"
