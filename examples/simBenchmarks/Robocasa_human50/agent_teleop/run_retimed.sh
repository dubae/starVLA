#!/usr/bin/env bash
# exp/robocasa_agent follow-up: convert the retimed agent demos (retime.py + fill_retime.sh) to LeRobot,
# then train SmolVLA with the same recipe / steps and run the same OSMesa eval (run_mix.sh with KIND=retimed).
# usage: run_retimed.sh [gpu=0] [run_id=retimed_smolvla_30k] [steps=30000]
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
G=${1:-0}; RUN=${2:-retimed_smolvla_30k}; STEPS=${3:-30000}
L=/mnt/nvme/duhoekim/logs/robocasa_agent; RP=/mnt/nvme/duhoekim/envs/robocasa/bin/python
mark() { echo "$1 $(date -Iseconds)" >> $L/times.txt; }
DS=playground/Datasets; RAW=$DS/robocasa_agent50_retimed_raw
TASKS=$($RP -c "from examples.simBenchmarks.Robocasa_human50.human50_tasks import AGENT_POC_TASKS as T; print(' '.join(T))")
use=$(df --output=pcent /mnt/nvme | tail -1 | tr -dc 0-9); [[ $use -le 75 ]] || { mark "DISK_FULL nvme ${use}%"; exit 1; }
if [[ ! -d $DS/robocasa_agent50_retimed ]]; then
  mark "convert_retimed_start"
  $RP -m examples.simBenchmarks.Robocasa_human50.train_files.convert_human50_to_lerobot --raw-root $RAW --out-root $DS/robocasa_agent50_retimed \
    --tasks $TASKS --demos-json $DS/robocasa_agent50_raw/matched_demos.json --num-workers 15 --overwrite > $L/convert_retimed.log 2>&1
  mark "convert_retimed(exit=$?)"
fi
KIND=retimed bash examples/simBenchmarks/Robocasa_human50/agent_teleop/run_mix.sh $G $RUN $STEPS
