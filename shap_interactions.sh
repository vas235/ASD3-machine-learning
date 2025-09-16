#!/bin/bash
#SBATCH --job-name=shap_interactions      # Name of the submission job
#SBATCH --output=shap_interactions.txt  # Log file for submission script
#SBATCH --cpus-per-task=16           # Minimal CPU usage
#SBATCH --time=100:00:00             # Give it 5 minutes (should finish quickly)
#SBATCH --mem=100G                # Minimal memory

export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
Rscript shap_interactions.R