#!/bin/bash
#SBATCH --job-name=pick_k4_seed
#SBATCH --output=pick_k4_seed.txt
#SBATCH --cpus-per-task=1
#SBATCH --mem=1G
#SBATCH --time=00:20:00

Rscript pick_k4_seed.R