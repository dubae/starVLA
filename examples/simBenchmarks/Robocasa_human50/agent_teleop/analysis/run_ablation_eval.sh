#!/usr/bin/env bash
# Inference-time ablations of a trained policy on the official OSMesa eval (same tasks / seeds / shards).
# usage: run_ablation_eval.sh <name> [run=human_smolvla_30k] [gpu=0]
#   env:  ABL_ENV="STARVLA_FLOW_NOISE_SCALE=0"  ABL_N_ACT=50  ABL_CLIENT_ARGS="--args.num-steps 50"
set -uo pipefail
cd "$(dirname "$0")" && cd "$(git rev-parse --show-toplevel)"
NAME=$1; RUN=${2:-human_smolvla_30k}; G=${3:-0}
L=/mnt/nvme/duhoekim/logs/robocasa_agent; mark() { echo "$1 $(date -Iseconds)" >> $L/times.txt; }
TASKS=$(/mnt/nvme/duhoekim/envs/starVLA/bin/python -c "from examples.simBenchmarks.Robocasa_human50.human50_tasks import AGENT_POC_TASKS as T; print(' '.join(T))")
CKPT=playground/Checkpoints/$RUN/final_model/pytorch_model.pt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
[[ -n "${ABL_ENV:-}" ]] && export ${ABL_ENV}
mark "abl_${RUN}_${NAME}_start"
STARVLA_LOG_TRAJ=1 MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=1 CKPT=$CKPT OUT_DIR=${CKPT%.*}.eval/robocasa_human50_osmesa_abl_${NAME} \
EVAL_TASKS="$TASKS" SERVER_GPU_IDS=$G RENDER_GPU_IDS=$G SERVERS_PER_GPU=4 BASE_PORT=$((6100 + 100 * G)) EPISODE_SHARDS=2 \
CLIENT_THREADS=1 SERVER_THREADS=8 N_EPISODES=50 N_ACT=${ABL_N_ACT:-50} SEED=0 MAX_PARALLEL=${MAX_PARALLEL:-24} \
CLIENT_ARGS="--args.n-video-episodes 0 ${ABL_CLIENT_ARGS:-}" STARVLA_PYTHON=/mnt/nvme/duhoekim/envs/starVLA/bin/python ROBOCASA_PYTHON=/mnt/nvme/duhoekim/envs/robocasa/bin/python \
  bash examples/simBenchmarks/Robocasa_human50/eval_files/run_eval.sh all > $L/abl_${RUN}_${NAME}.log 2>&1
mark "abl_${RUN}_${NAME}_end(exit=$?)"
