#!/usr/bin/env bash
# exp/libero_lowpass: evaluate one run on the four LIBERO suites (10 tasks x 50 fixed initial states each,
# N_ACT=10, seed 7, bench_forget client), two suites at a time. Policy servers on SERVER_GPU, EGL rendering on
# RENDER_GPU (kept apart). usage (repo root): eval_all.sh <run_id> <server_gpu> <render_gpu>
set -uo pipefail
cd "$(dirname "$0")" && cd "$(git rev-parse --show-toplevel)"
RUN=$1; SG=$2; RG=$3
L=/mnt/nvme/duhoekim/logs/libero_lp; mark() { echo "$1 $(date -Iseconds)" >> $L/times.txt; }
CKPT=playground/Checkpoints/$RUN/final_model/pytorch_model.pt
[[ -f $CKPT ]] || { mark "MISSING_$CKPT"; exit 1; }
export STARVLA_PYTHON=/mnt/nvme/duhoekim/envs/starVLA/bin/python LIBERO_PYTHON=/mnt/nvme/duhoekim/envs/libero/bin/python \
  LIBERO_HOME=/mnt/nvme/duhoekim/code/LIBERO N_EPISODES=50 N_ACT=${N_ACT:-10} SEED=7 SERVER_GPU=$SG RENDER_GPU=$RG SERVERS=2
mark "eval_${RUN}_start"
i=0
for pair in "libero_spatial libero_object" "libero_goal libero_10"; do
  P=()
  for s in $pair; do
    CKPT=$CKPT SUITE=$s BASE_PORT=$((6400 + 100 * SG + 10 * i)) OUT_DIR=${CKPT%.*}.eval/$s \
      bash examples/experiments/bench_forget/eval_files/run_eval_libero.sh > $L/eval_${RUN}_${s}.log 2>&1 &
    P+=($!); i=$((i + 1))
  done
  for p in "${P[@]}"; do wait $p; done
done
mark "eval_${RUN}_end"
