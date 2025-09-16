#!/bin/bash
#SBATCH --job-name=get_shap      # Name of the submission job
#SBATCH --output=get_shap.txt  # Log file for submission script
#SBATCH --cpus-per-task=1           # Minimal CPU usage
#SBATCH --time=48:00:00             # Give it 5 minutes (should finish quickly)
#SBATCH --mem=30G                # Minimal memory 1000G


Rscript get_shap.R