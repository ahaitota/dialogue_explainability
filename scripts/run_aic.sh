#!/bin/bash
#SBATCH -J b1_attnlrp
#SBATCH -p gpu
#SBATCH -G 1
#SBATCH --exclude=gpu-node2
#SBATCH --gpus=nvidia_geforce_rtx_3090:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 7-00:00:00
#SBATCH -o /home/haitotaa/dialogue_explainability/logs/%j.out
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=alina.haitota451@student.cuni.cz

# Runs a pipeline stage (default: B1 AttnLRP) on the UFAL AIC cluster.
#
# Usage:
#   sbatch --export=ALL,CONFIG=configs/experiment_qwen.yaml scripts/run_aic.sh
#   # CONFIG defaults to configs/experiment_qwen.yaml if not set.
#   # Default: one 24 GB RTX 3090; node2 is excluded for its incompatible environment.
#   # Override the GPU type at submission; Slurm queues until it becomes available:
#   sbatch --gpus=nvidia_l4:1 --export=ALL,CONFIG=...,STAGE=... scripts/run_aic.sh
#   # Any GPU outside node2, including 15/16 GB cards (only for tasks that fit):
#   sbatch --gpus=1 --export=ALL,CONFIG=...,STAGE=... scripts/run_aic.sh
#   # Other types: nvidia_rtx_a4000 (16 GB), nvidia_a16 (15 GB).
#   # Node memory features cannot select between different GPUs on the same node.
#   # Keep B3/B4 on the same GPU model as Step A to avoid numerical replay differences.
#   # Override other SBATCH options at submit time too, e.g.:
#   sbatch -t 1-00:00:00 --export=ALL,CONFIG=... scripts/run_aic.sh
#
#
# PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True reduces memory fragmentation,
# which matters for B1: it keeps one large retained backward graph alive per
# example.

set -euo pipefail

REPO="/home/haitotaa/dialogue_explainability"  
LOG_DIR="$REPO/logs"

mkdir -p "$LOG_DIR"
LOG_FILE="$LOG_DIR/${SLURM_JOB_ID:-local}.log"
exec > >(tee -a "$LOG_FILE") 2>&1

nvidia-smi

CONFIG="${CONFIG:-configs/experiment_qwen.yaml}"
CONFIG_PATH="$CONFIG"
[[ "$CONFIG_PATH" != /* ]] && CONFIG_PATH="$REPO/$CONFIG_PATH"

if [[ ! -f "$CONFIG_PATH" ]]; then
    echo "ERROR: config file not found: $CONFIG_PATH" >&2
    exit 1
fi

# --- Repo-local cache/temp (uses project storage quota, not $HOME) --------
CACHE_ROOT="$REPO/.cache"
export TMPDIR="$CACHE_ROOT/tmp"
export HF_HOME="$CACHE_ROOT/hf"
export HF_DATASETS_CACHE="$CACHE_ROOT/hf/datasets"
export HUGGINGFACE_HUB_CACHE="$CACHE_ROOT/hf/hub"
export TRANSFORMERS_CACHE="$CACHE_ROOT/hf/transformers"
export XDG_CACHE_HOME="$CACHE_ROOT"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
mkdir -p "$TMPDIR" "$HF_HOME" "$HF_DATASETS_CACHE" "$HUGGINGFACE_HUB_CACHE" "$TRANSFORMERS_CACHE"

# --- Environment: activate the venv  ---
cd "$REPO"
source ".venv/bin/activate"

echo "Job:      ${SLURM_JOB_ID:-local}"
echo "Node:     $(hostname)"
echo "Config:   $CONFIG_PATH"
echo "Stage:    ${STAGE:-b1}"
echo "Task:     ${TASK:-<all>}"
echo "Setup:    ${SETUP:-<all>}"
echo "Started:  $(date)"

# --- Run the stage (b1 -> results/attnlrp/, b2 -> results/patching/) ------
STAGE="${STAGE:-b1}"
STAGE_ARGS=()
[[ -n "${TASK:-}" ]] && STAGE_ARGS+=(--task "$TASK")
[[ -n "${SETUP:-}" ]] && STAGE_ARGS+=(--setup "$SETUP")
# step_c is the only stage split into phases (evidence/synthesis/judge)
[[ -n "${PHASE:-}" ]] && STAGE_ARGS+=(--phase "$PHASE")
# the parser is the only stage that rewrites its own input, so re-parsing is opt-in
[[ -n "${FORCE:-}" ]] && STAGE_ARGS+=(--force)
python "scripts/run_${STAGE}.py" "$CONFIG_PATH" "${STAGE_ARGS[@]}"

echo "Finished: $(date)"
