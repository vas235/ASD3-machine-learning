#!/bin/bash
#SBATCH --job-name=rds_to_viz      # Name of the submission job
#SBATCH --output=rds_to_viz.txt  # Log file for submission script
#SBATCH --cpus-per-task=1           # Minimal CPU usage
#SBATCH --time=00:30:00             # Give it 5 minutes (should finish quickly)
#SBATCH --mem=25G                # Minimal memory


Rscript rds_to_viz.R