#!/bin/bash
# Step 2: array job; task i does primes i, i+K, i+2K, ... (K = number of array tasks).
# Each finished prime is saved at once, so a preempted or timed-out task loses only the prime it was on:
# resubmit the same array and it skips what is done. The last task to finish prints and saves G_N.
#SBATCH -J ocp-primes
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH -t 24:00:00
#SBATCH -o logs/primes_%A_%a.out
cd "$SLURM_SUBMIT_DIR"
python3 mps_big2.py "$N" --task "$SLURM_ARRAY_TASK_ID" --ntasks "$SLURM_ARRAY_TASK_COUNT" --workers "$SLURM_CPUS_PER_TASK"
