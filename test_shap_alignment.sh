#!/bin/bash
#SBATCH --job-name=test_shap_alignment
#SBATCH --output=test_shap_alignment.txt
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G


Rscript test_shap_alignment.R
