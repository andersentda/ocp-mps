#!/bin/bash
# Step 1: build the transfer matrices (one node). Submit with submit.sh, which fills in N, account and QOS.
#SBATCH -J ocp-plan
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH -o logs/plan_%j.out
cd "$SLURM_SUBMIT_DIR"
python3 mps_big2.py "$N" --plan-only --workers "$SLURM_CPUS_PER_TASK"
