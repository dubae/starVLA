#!/usr/bin/env bash
# exp/action_diffusability: one run = train (RoboCasa Human-50 SmolVLA recipe of exp/robocasa_agent: full FT,
# 1 GPU, batch 32, 30k steps, seed 42, 15 non-PnP tasks) -> OSMesa eval (15 tasks x 50, N_ACT 50, seed 0)
# -> flow-loss-by-noise-level probe on the run's own training frames.
# usage: [CHUNK=16] run.sh <gpu> <kind> [steps=30000]
#   CHUNK (default 50): action chunk length = action_horizon = N_ACT at eval; run id <kind>_c<CHUNK>_smolvla_30k when != 50
#   human / agent  the plain baselines (exp/robocasa_agent recipe), for the CHUNK != 50 reruns
#   human_dequant  human data, uniform dequantization of the arm lattice at train time (E2, STARVLA_DEQUANT=1)
#   human_tunif    human data, training t ~ U(0,1) instead of Beta(1.5,1) (E4, STARVLA_TIME_BETA=1,1)
#   agent_hqdz     agent data on the human lattice + human-matched deadzone, info kept by error feedback (E1)
#   agent_hq       agent data on the human lattice only (E1 decomposition)
#   human_ep3/ep6  human data, arm commands DCT low-passed per episode at 3 / 6 Hz (make_dct_lp_dataset.py)
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
[[ "$(git branch --show-current)" == "exp/action_diffusability" ]] || { echo "wrong branch"; exit 1; }
G=$1; K=$2; STEPS=${3:-30000}; CHUNK=${CHUNK:-50}
if [[ $CHUNK == 50 ]]; then RUN=${K}_smolvla_30k; else RUN=${K}_c${CHUNK}_smolvla_30k; fi
MIX=robocasa_agent_poc_chunk${CHUNK}
ENV=/mnt/nvme/duhoekim/envs/starVLA
L=/mnt/nvme/duhoekim/logs/action_diff; mkdir -p $L/probe
mark() { echo "$1 $(date -Iseconds)" >> $L/times.txt; }
disk_ok() { [[ $(df --output=pcent /mnt/nvme | tail -1 | tr -dc 0-9) -le 75 ]] || { mark "DISK_FULL_nvme_${RUN}"; exit 1; }; }
case $K in
  human)         DATA=robocasa_human50_matched; SRC=human ;;
  agent)         DATA=robocasa_agent50; SRC=agent ;;
  human_dequant) DATA=robocasa_human50_matched; SRC=human; export STARVLA_DEQUANT=1 ;;
  human_tunif)   DATA=robocasa_human50_matched; SRC=human; export STARVLA_TIME_BETA=1.0,1.0 ;;
  agent_hqdz)    DATA=robocasa_agent50_hqdz; SRC=agent_hqdz ;;
  agent_hq)      DATA=robocasa_agent50_hq; SRC=agent_hq ;;
  human_ep3)     DATA=robocasa_human50_ep3; SRC=human_ep3 ;;
  human_ep6)     DATA=robocasa_human50_ep6; SRC=human_ep6 ;;
  *) echo "unknown kind $K"; exit 1 ;;
esac
export HF_HOME=/mnt/nvme/duhoekim/hf_home TRANSFORMERS_CACHE=/mnt/nvme/duhoekim/hf_home/hub WANDB_MODE=online
export CUDA_HOME=$ENV PATH=$ENV/bin:$PATH COLUMNS=4000
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
CKPT=playground/Checkpoints/$RUN/final_model/pytorch_model.pt
if [[ ! -f $CKPT ]]; then
  disk_ok; mark "train_${RUN}_start"
  CUDA_VISIBLE_DEVICES=$G MAIN_PORT=$((29500 + G)) STARVLA_ENV=$ENV CONDA_PREFIX=$ENV \
  CONFIG_YAML=examples/simBenchmarks/Robocasa_human50/train_files/starvla_smolvla_full_robocasa_human50.yaml \
  MIXTURE=$MIX MODEL_TAG=smolvla_$K DATA_ROOT=playground/Datasets/$DATA \
  NUM_GPUS=1 BATCH=32 MAX_STEPS=$STEPS SAVE_EVERY=10000 EVAL_EVERY=5000 LOG_EVERY=50 RUN_ID=$RUN \
    bash examples/simBenchmarks/Robocasa_human50/train_files/run_robocasa_human50.sh --framework.action_model.action_horizon $CHUNK > $L/train_${RUN}.log 2>&1
  mark "train_${RUN}_end(exit=$?)"
fi
[[ -f $CKPT ]] || { mark "MISSING_$CKPT"; exit 1; }
unset STARVLA_DEQUANT STARVLA_TIME_BETA   # eval and probe see the recorded data / default code path
TASKS=$($ENV/bin/python -c "from examples.simBenchmarks.Robocasa_human50.human50_tasks import AGENT_POC_TASKS as T; print(' '.join(T))")
disk_ok
exec 9> $L/eval.lock; flock 9   # one sim eval on the pod at a time (CPU / RAM budget)
mark "eval_${RUN}_start"
MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=1 CKPT=$CKPT OUT_DIR=${CKPT%.*}.eval/robocasa_human50_osmesa \
EVAL_TASKS="$TASKS" SERVER_GPU_IDS=$G RENDER_GPU_IDS=$G SERVERS_PER_GPU=4 BASE_PORT=$((6100 + 100 * G)) EPISODE_SHARDS=2 \
CLIENT_THREADS=1 SERVER_THREADS=8 N_EPISODES=50 N_ACT=$CHUNK SEED=0 MAX_PARALLEL=${MAX_PARALLEL:-24} \
CLIENT_ARGS="--args.n-video-episodes 1" STARVLA_PYTHON=$ENV/bin/python ROBOCASA_PYTHON=/mnt/nvme/duhoekim/envs/robocasa/bin/python \
  bash examples/simBenchmarks/Robocasa_human50/eval_files/run_eval.sh all > $L/eval_${RUN}.log 2>&1
mark "eval_${RUN}_end(exit=$?)"
flock -u 9
mark "probe_${RUN}_start"
CUDA_VISIBLE_DEVICES=$G STARVLA_PROBE_OUT=$L/probe $ENV/bin/python -m examples.simBenchmarks.Robocasa_human50.agent_teleop.analysis.model_probe \
  --run $RUN --source $SRC --nfe 1,10 --tag fast > $L/probe_${RUN}.log 2>&1
mark "probe_${RUN}_end(exit=$?)"
mark "${RUN}_DONE"
