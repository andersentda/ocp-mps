#!/bin/bash
# usage:  bash pace/submit.sh N ACCOUNT [QOS] [TASKS] [CPUS_PER_TASK] [MEM_PER_TASK] [HOURS]
#   ACCOUNT  your Phoenix charge account (gts-... or gtris-...; `pace-quota` lists it)
#   QOS      inferno (charged to the account, default) or embers (free backfill, preemptible)
# example: bash pace/submit.sh 16 gtris-<yourid> inferno 16 4 128G 24
set -e
N=$1; ACCT=$2; QOS=${3:-inferno}; TASKS=${4:-16}; CPUS=${5:-4}; MEM=${6:-32G}; HRS=${7:-24}
cd "$(dirname "$0")/.."; mkdir -p logs
jid=$(sbatch --parsable -A "$ACCT" -q "$QOS" --export=ALL,N="$N" pace/plan.sbatch)
echo "plan job $jid"
sbatch -A "$ACCT" -q "$QOS" --dependency=afterok:"$jid" --array=0-$((TASKS-1)) \
       --cpus-per-task="$CPUS" --mem="$MEM" -t "$HRS":00:00 --export=ALL,N="$N" pace/primes.sbatch
