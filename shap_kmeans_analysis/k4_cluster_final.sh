#!/bin/bash
#SBATCH --job-name=k4_cluster_final
#SBATCH --output=k4_cluster_final.txt
#SBATCH --cpus-per-task=1
#SBATCH --mem=25G
#SBATCH --time=01:30:00

Rscript k4_cluster_final.R
