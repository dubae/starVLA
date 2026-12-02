#!/usr/bin/env bash
# Re-execute every agent demo without stops and at the human demo length (retime.py), all PoC tasks.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
L=/mnt/nvme/duhoekim/logs/robocasa_agent/retime; mkdir -p $L
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
PY=/mnt/nvme/duhoekim/envs/robocasa/bin/python
TASKS=${TASKS:-$(/mnt/nvme/duhoekim/envs/starVLA/bin/python -c "from examples.simBenchmarks.Robocasa_human50.human50_tasks import AGENT_POC_TASKS as T; print(' '.join(T))")}
for t in $TASKS; do
  echo "start $t $(date -Iseconds)" >> $L/times.txt
  $PY -m examples.simBenchmarks.Robocasa_human50.agent_teleop.retime --task $t --workers ${WORKERS:-14} --gpus ${GPUS:-1} ${EXTRA:-} > $L/$t.log 2>&1
  echo "end $t exit=$? $(date -Iseconds) $(grep -E "^\[$t\]" $L/$t.log)" >> $L/times.txt
done
echo "RETIME_DONE $(date -Iseconds)" >> $L/times.txt
