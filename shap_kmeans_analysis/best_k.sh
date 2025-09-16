#!/bin/bash
#SBATCH --job-name=best_k
#SBATCH --output=best_k.txt
#SBATCH --cpus-per-task=1
#SBATCH --mem=5G
#SBATCH --time=00:20:00

Rscript best_k.R