#!/bin/bash
# start with v4.2 (--dense), SIGKILL mid-sweep, restart the same command with v5: stale dense files must be ignored/removed
N=15; S=/tmp/m5_s1,/tmp/m5_s2; OUT=/tmp/m5_t$N
rm -rf /tmp/m5_s1 /tmp/m5_s2 $OUT; mkdir -p $OUT/N$N && cp -r /tmp/v5/N$N/plan $OUT/N$N/
cd "$(dirname "$0")/.."
setsid python3 mps_big2.py $N --dense --workers 2 --scratch $S --outdir $OUT > /tmp/m5.a.log 2>&1 &
PID=$!
while kill -0 $PID 2>/dev/null; do grep -qs "L cut 9" /tmp/m5_s?/N$N/*/progress.log && { kill -9 -- -$PID; break; }; sleep 0.1; done
sleep 1
echo "dense files before v5 restart: $(find /tmp/m5_s1 /tmp/m5_s2 -name 'L*_*.npy' | wc -l), size $(du -sh /tmp/m5_s1 /tmp/m5_s2 | awk '{print $1}' | tr '\n' ' ')"
python3 mps_big2.py $N --workers 2 --scratch $S --outdir $OUT > /tmp/m5.b.log 2>&1
grep -E "matches|stable|divides" /tmp/m5.b.log
grep -h "removed" /tmp/m5_s?/N$N/*/progress.log 2>/dev/null | head -2
echo "leftover scratch files: $(find /tmp/m5_s1 /tmp/m5_s2 -type f 2>/dev/null | wc -l)"
