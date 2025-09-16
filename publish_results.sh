#!/bin/bash
#SBATCH --job-name=publish_results            # job name
#SBATCH --output=publish_results.txt          # log file
#SBATCH --cpus-per-task=1                     # 1 CPU
#SBATCH --time=00:10:00                       # 10 minutes
#SBATCH --mem=2G                              # 2 GB RAM

set -euo pipefail

# --- destinations ---
dests=(
  "/projects/genomic-ml/vas235/results"
  "/home/vas235/asd3_ml_results"
  "/scratch/vas235/asd3_ml_results"
)

# --- sources (order = precedence; later rsync wins on conflicts) ---
src1="/scratch/vas235/ASD3_ML/2016_2023_SOAK/plots"
src2="/scratch/vas235/ASD3_ML/2016_2023_SOAK/2016_2023_fairness_SOAK/plots"
src3="/scratch/vas235/ASD3_ML/2016_2023_SOAK/shap_kmeans_analysis/k4_cluster_analysis_results"

# staging dir (atomic fan-out)
staging_root="/projects/genomic-ml/vas235"
mkdir -p "$staging_root"
tmp=$(mktemp -d "$staging_root/.results.staging.XXXXXX")
trap 'rm -rf "$tmp"' EXIT

# build union in staging (only copy if source exists)
for s in "$src1" "$src2" "$src3"; do
  if [[ -d "$s" ]]; then
    rsync -a "$s"/ "$tmp"/
  else
    echo "WARNING: source not found, skipping: $s"
  fi
done

# mirror union -> each destination (overwrite + delete stale files)
for d in "${dests[@]}"; do
  mkdir -p "$d"
  rsync -a --delete "$tmp"/ "$d"/
done

echo "Published union of:"
printf '  - %s\n' "$src1" "$src2" "$src3"
echo "to:"
printf '  - %s\n' "${dests[@]}"
