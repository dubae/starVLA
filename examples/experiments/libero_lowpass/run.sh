#!/usr/bin/env bash
# exp/libero_lowpass: SmolVLA on all four LIBERO suites (RoboCasa layout), recorded vs low-passed arm commands.
# usage (repo root): run.sh <raw|lp5> <gpu> [steps=20000]
#   train on <gpu>; evaluation is done separately with eval_all.sh (needs a free render GPU).
set -uo pipefail
cd "$(dirname "$0")" && cd "$(git rev-parse --show-toplevel)"
[[ "$(git branch --show-current)" == "exp/libero_lowpass" ]] || { echo "wrong branch"; exit 1; }
V=$1; G=$2; STEPS=${3:-20000}
case $V in raw) ROOT=playground/Datasets/libero4_rl ;; lp5) ROOT=playground/Datasets/libero4_rl_lp5 ;; *) echo "raw|lp5"; exit 1 ;; esac
RUN=libero4_${V}_smolvla_$((STEPS / 1000))k
L=/mnt/nvme/duhoekim/logs/libero_lp; mkdir -p $L
mark() { echo "$1 $(date -Iseconds)" >> $L/times.txt; }
ENV=/mnt/nvme/duhoekim/envs/starVLA
export HF_HOME=/mnt/nvme/duhoekim/hf_home TRANSFORMERS_CACHE=/mnt/nvme/duhoekim/hf_home/hub WANDB_MODE=online
export CUDA_HOME=$ENV PATH=$ENV/bin:$PATH COLUMNS=4000
mark "train_${RUN}_start"
CUDA_VISIBLE_DEVICES=$G MAIN_PORT=$((29500 + G)) STARVLA_ENV=$ENV CONDA_PREFIX=$ENV \
CONFIG_YAML=examples/experiments/libero_lowpass/train_files/starvla_smolvla_libero4.yaml \
MIXTURE=libero4_robocasa_layout_chunk50 DATA_ROOT=$ROOT MODEL_TAG=smolvla_$V \
NUM_GPUS=1 BATCH=32 MAX_STEPS=$STEPS SAVE_EVERY=$STEPS EVAL_EVERY=100000 LOG_EVERY=50 RUN_ID=$RUN \
  bash examples/simBenchmarks/Robocasa_human50/train_files/run_robocasa_human50.sh > $L/train_${RUN}.log 2>&1
mark "train_${RUN}_end(exit=$?)"
