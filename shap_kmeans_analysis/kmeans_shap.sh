#!/bin/bash
#SBATCH --job-name=kmeans_shap
#SBATCH --output=logs/kmeans_shap_%a.txt
#SBATCH --array=1-120
#SBATCH --cpus-per-task=1
#SBATCH --mem=10G
#SBATCH --time=24:00:00

Rscript kmeans_shap.R ${SLURM_ARRAY_TASK_ID} 1