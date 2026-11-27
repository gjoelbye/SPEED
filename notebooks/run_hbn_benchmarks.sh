#!/bin/bash
# =============================================================================
# HBN benchmark runner — one GPU per benchmark, SLURM array
# =============================================================================
# Each array task trains one entry of notebooks/run_benchmark.py::BENCHMARKS
# and saves every artefact (checkpoint, history, predictions, plots, summary)
# under /scratch/agjma/HBN_SPEED_benchmarks/<name>/.
#
# Submit:
#   mkdir -p /home/agjma/SPEED/logs/hbn_bench
#   sbatch slurm/run_hbn_benchmarks.sh                        # all 76
#   sbatch --array=0,17 slurm/run_hbn_benchmarks.sh           # pick a subset
#   sbatch --array=0-75 slurm/run_hbn_benchmarks.sh --force   # re-run all
#
# The runner skips benchmarks whose summary.json already exists (idempotent
# resubmit is cheap). Pass --force at the end of the sbatch line to retrain.
#
# After the array finishes, commit the figures into the notebook so it
# renders without a kernel (e.g. GitHub preview):
#
#   conda activate EEGModel
#   jupyter nbconvert --to notebook --execute --inplace \
#       --ExecutePreprocessor.timeout=600 \
#       notebooks/hbn_downstream_evaluation.ipynb
# =============================================================================

#SBATCH --partition=titans
#SBATCH --job-name=hbn_bench
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=40G
#SBATCH --time=04:00:00
#SBATCH --output=/home/agjma/SPEED/logs/hbn_bench/%x-%A-%a.out
#SBATCH --array=0-75
#SBATCH --export=ALL

set -euo pipefail
: "${SLURM_ARRAY_TASK_ID:?submit via sbatch --array=...}"

source ~/.bashrc
eval "$(conda shell.bash hook)"
conda activate EEGModel

cd /home/agjma/SPEED

echo "============================================"
echo "Job:   ${SLURM_JOB_ID:-n/a} task ${SLURM_ARRAY_TASK_ID}"
echo "Node:  $(hostname)"
echo "GPU:   ${CUDA_VISIBLE_DEVICES:-n/a}"
echo "Start: $(date +%F-%T)"
echo "============================================"

# "$@" forwards any extra flags passed on the sbatch command line to the
# Python script (e.g. --force, --max-epochs 30).
python notebooks/run_benchmark.py --index "${SLURM_ARRAY_TASK_ID}" "$@"

echo "============================================"
echo "Done:  $(date +%F-%T)"
echo "============================================"
