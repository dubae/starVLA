#!/usr/bin/env bash
# exp/robocasa_agent: SmolVLA full FT (baseline A recipe, 1 GPU, batch 32) on the 16 non-PnP tasks.
# usage: train.sh <gpu> <human|agent|mix|retimed|human_lp5> <run_id> <max_steps> <save_every> [extra overrides...]
#   human -> playground/Datasets/robocasa_human50_matched (Human-50 demos of the scenes both sources solved)
#   agent -> playground/Datasets/robocasa_agent50 (same scenes, agent actions)
#   retimed -> playground/Datasets/robocasa_agent50_retimed (agent demos without stops, at human length; retime.py)
#   mix   -> playground/Datasets/robocasa_mix50 (human/ + agent/ symlinks; both sets, 1500 demos)
# MIXTURE (env) selects the task set, default robocasa_agent_poc_chunk50.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
export HF_HOME=${HF_HOME:-/mnt/nvme/duhoekim/hf_home} TRANSFORMERS_CACHE=${TRANSFORMERS_CACHE:-/mnt/nvme/duhoekim/hf_home/hub}
export WANDB_MODE=${WANDB_MODE:-online}
ENV=${STARVLA_ENV_PREFIX:-/mnt/nvme/duhoekim/envs/starVLA}
export CUDA_HOME=$ENV PATH=$ENV/bin:$PATH COLUMNS=4000
GPU=$1; KIND=$2; RUN=$3; STEPS=$4; SAVE=$5; shift 5
case $KIND in
  human) export DATA_ROOT=playground/Datasets/robocasa_human50_matched ;;
  agent) export DATA_ROOT=playground/Datasets/robocasa_agent50 ;;
  mix) export DATA_ROOT=playground/Datasets/robocasa_mix50; MIXTURE=${MIXTURE:-robocasa_agent_poc_mix_chunk50} ;;
  retimed) export DATA_ROOT=playground/Datasets/robocasa_agent50_retimed ;;
  human_lp5) export DATA_ROOT=playground/Datasets/robocasa_human50_lp5 ;;  # analysis/make_lp_dataset.py
  *) echo "unknown kind $KIND"; exit 1 ;;
esac
[[ "$(git branch --show-current)" == "exp/robocasa_agent" ]] || { echo "wrong branch $(git branch --show-current)"; exit 1; }
CUDA_VISIBLE_DEVICES=$GPU MAIN_PORT=$((29500 + GPU)) STARVLA_ENV=$ENV CONDA_PREFIX=$ENV \
CONFIG_YAML=examples/simBenchmarks/Robocasa_human50/train_files/starvla_smolvla_full_robocasa_human50.yaml \
MIXTURE=${MIXTURE:-robocasa_agent_poc_chunk50} MODEL_TAG=smolvla_$KIND \
NUM_GPUS=1 BATCH=32 MAX_STEPS=$STEPS SAVE_EVERY=$SAVE EVAL_EVERY=${EVAL_EVERY:-5000} LOG_EVERY=${LOG_EVERY:-50} RUN_ID=$RUN \
  bash examples/simBenchmarks/Robocasa_human50/train_files/run_robocasa_human50.sh "$@"
