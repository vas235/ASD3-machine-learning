#!/bin/bash
#SBATCH --job-name=k4_stability
#SBATCH --output=logs/k4_stability_%a.txt
#SBATCH --array=1-40
#SBATCH --cpus-per-task=2
#SBATCH --mem=20G
#SBATCH --time=24:00:00

# args: k row_norm nstart seed [winsor_p]
Rscript k4_stability.R 4 1 25 ${SLURM_ARRAY_TASK_ID} 0.01
