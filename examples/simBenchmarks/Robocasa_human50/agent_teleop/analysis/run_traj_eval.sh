#!/usr/bin/env bash
# Re-run the official OSMesa eval (same tasks, seeds, shards) with per-step action / eef logging
# (STARVLA_LOG_TRAJ=1) for rollout failure analysis.  usage: run_traj_eval.sh [run=human_smolvla_30k] [gpu=0]
set -uo pipefail
cd "$(dirname "$0")" && cd "$(git rev-parse --show-toplevel)"
RUN=${1:-human_smolvla_30k}; G=${2:-0}
L=/mnt/nvme/duhoekim/logs/robocasa_agent; mark() { echo "$1 $(date -Iseconds)" >> $L/times.txt; }
TASKS=$(/mnt/nvme/duhoekim/envs/starVLA/bin/python -c "from examples.simBenchmarks.Robocasa_human50.human50_tasks import AGENT_POC_TASKS as T; print(' '.join(T))")
CKPT=playground/Checkpoints/$RUN/final_model/pytorch_model.pt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mark "traj_eval_${RUN}_start"
STARVLA_LOG_TRAJ=1 MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=1 CKPT=$CKPT OUT_DIR=${CKPT%.*}.eval/robocasa_human50_osmesa_traj \
EVAL_TASKS="$TASKS" SERVER_GPU_IDS=$G RENDER_GPU_IDS=$G SERVERS_PER_GPU=4 BASE_PORT=$((6100 + 100 * G)) EPISODE_SHARDS=2 \
CLIENT_THREADS=1 SERVER_THREADS=8 N_EPISODES=50 N_ACT=50 SEED=0 MAX_PARALLEL=${MAX_PARALLEL:-24} \
CLIENT_ARGS="--args.n-video-episodes 0" STARVLA_PYTHON=/mnt/nvme/duhoekim/envs/starVLA/bin/python ROBOCASA_PYTHON=/mnt/nvme/duhoekim/envs/robocasa/bin/python \
  bash examples/simBenchmarks/Robocasa_human50/eval_files/run_eval.sh all > $L/traj_eval_${RUN}.log 2>&1
mark "traj_eval_${RUN}_end(exit=$?)"
