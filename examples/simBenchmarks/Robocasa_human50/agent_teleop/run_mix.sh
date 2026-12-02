#!/usr/bin/env bash
# exp/robocasa_agent follow-up: SmolVLA on human + agent demos of the same 750 scenes (1500 demos),
# same recipe and step count as the human / agent runs, then the same OSMesa eval.
# usage: run_mix.sh [gpu=0] [run_id=mix_smolvla_30k] [steps=30000]
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
G=${1:-0}; RUN=${2:-mix_smolvla_30k}; STEPS=${3:-30000}; K=${KIND:-mix}  # KIND=retimed: the retimed agent data
L=/mnt/nvme/duhoekim/logs/robocasa_agent; mkdir -p $L
mark() { echo "$1 $(date -Iseconds)" >> $L/times.txt; }
TASKS=$(/mnt/nvme/duhoekim/envs/starVLA/bin/python -c "from examples.simBenchmarks.Robocasa_human50.human50_tasks import AGENT_POC_TASKS as T; print(' '.join(T))")
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
if [[ ! -f playground/Checkpoints/$RUN/final_model/pytorch_model.pt ]]; then
  mark "train_${K}${TAG:-}_start"
  WANDB_MODE=online bash examples/simBenchmarks/Robocasa_human50/agent_teleop/train.sh $G $K $RUN $STEPS 10000 ${TRAIN_EXTRA:-} > $L/train_${K}${TAG:-}.log 2>&1
  mark "train_${K}${TAG:-}_end(exit=$?)"
fi
CKPT=playground/Checkpoints/$RUN/final_model/pytorch_model.pt
[[ -f $CKPT ]] || { mark "MISSING_$CKPT"; exit 1; }
mark "eval_${K}${TAG:-}_start"
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=1 CKPT=$CKPT OUT_DIR=${CKPT%.*}.eval/robocasa_human50_osmesa \
EVAL_TASKS="$TASKS" SERVER_GPU_IDS=$G RENDER_GPU_IDS=$G SERVERS_PER_GPU=4 BASE_PORT=$((6100 + 100 * G)) EPISODE_SHARDS=2 \
CLIENT_THREADS=1 SERVER_THREADS=8 N_EPISODES=50 N_ACT=50 SEED=0 MAX_PARALLEL=${MAX_PARALLEL:-24} \
CLIENT_ARGS="--args.n-video-episodes 1" STARVLA_PYTHON=/mnt/nvme/duhoekim/envs/starVLA/bin/python ROBOCASA_PYTHON=/mnt/nvme/duhoekim/envs/robocasa/bin/python \
  bash examples/simBenchmarks/Robocasa_human50/eval_files/run_eval.sh all > $L/eval_${K}${TAG:-}.log 2>&1
mark "eval_${K}${TAG:-}_end(exit=$?)"
mark "${K^^}${TAG:-}_DONE"
