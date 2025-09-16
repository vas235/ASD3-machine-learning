#!/bin/bash
#SBATCH --job-name=ml_to_registry      # Name of the submission job
#SBATCH --output=ml_to_registry.txt  # Log file for submission script
#SBATCH --cpus-per-task=1           # Minimal CPU usage
#SBATCH --time=00:20:00             # Give it 10 minutes (should finish quickly)
#SBATCH --mem=30000M                  # Minimal memory


Rscript ml_to_registry.R