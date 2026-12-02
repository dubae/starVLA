#!/bin/bash
# Re-record the scenes the first retime pass could not reproduce, with fallback variants
# (length floor for compressed scenes, more gains/leads, longer tail), merged into the same HDF5.
#   bash fill_retime.sh [round=1]
set -u
cd "$(dirname "$0")/../../../.."
R=${1:-1}
L=/mnt/nvme/duhoekim/logs/robocasa_agent/retime
PY=/mnt/nvme/duhoekim/envs/robocasa/bin/python
V=${VARIANTS:-"0.5:10:0.75,1.0:10:0.75,0.5:10:0.9,1.0:10:0.9,0.5:10:1.0,1.0:10:1.0,1.0:3,0.5:3,2.0:10,1.0:25,0.5:0,1.0:3:1.0,2.0:10:1.0,1.0:25:1.0"}
TASKS=$($PY -c "from examples.simBenchmarks.Robocasa_human50.human50_tasks import AGENT_POC_TASKS as T; print(' '.join(T))")
for t in $TASKS; do
  prev=$L/$t.log; [ "$R" -gt 1 ] && prev=$L/fill$((R-1))_$t.log
  D=$(grep "  FAIL" $prev | awk '{print $2}' | tr '\n' ' ')
  [ -z "$D" ] && continue
  echo "start fill$R $t $(date -Is) [$D]" >> $L/times.txt
  MUJOCO_GL=egl OMP_NUM_THREADS=1 $PY -m examples.simBenchmarks.Robocasa_human50.agent_teleop.retime --task $t \
    --demos $D --workers ${WORKERS:-14} --gpus ${GPUS:-1} --variants "$V" --tail ${TAIL:-120} --append > $L/fill${R}_$t.log 2>&1
  echo "end fill$R $t exit=$? $(date -Is) $(grep '^\[' $L/fill${R}_$t.log | tail -1)" >> $L/times.txt
done
echo "FILL${R}_DONE $(date -Is)" >> $L/times.txt
