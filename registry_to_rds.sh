#!/bin/bash
#SBATCH --job-name=registry_to_rds      # Name of the submission job
#SBATCH --output=registry_to_rds.txt  # Log file for submission script
#SBATCH --cpus-per-task=1           # Minimal CPU usage
#SBATCH --time=4:00:00             # Give it 5 minutes (should finish quickly)
#SBATCH --mem=1000G                # Minimal memory


Rscript registry_to_rds.R