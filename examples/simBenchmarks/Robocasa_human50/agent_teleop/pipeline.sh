#!/usr/bin/env bash
# exp/robocasa_agent end-to-end: record agent demos -> matched human/agent LeRobot datasets ->
# train human & agent SmolVLA concurrently (GPU0 / GPU1) -> evaluate both (official protocol, AGENT_POC_TASKS).
# Resumable: every stage skips work whose output exists. Run from the worktree root:
#   nohup bash examples/simBenchmarks/Robocasa_human50/agent_teleop/pipeline.sh > $LOG_DIR/pipeline.log 2>&1 &
# Env: STEPS (30000), SAVE (10000), COLLECT_WORKERS (20), MAX_PARALLEL (eval clients per model, 24),
#      SKIP_COLLECT / SKIP_TRAIN / SKIP_EVAL = 1.
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
[[ "$(git branch --show-current)" == "exp/robocasa_agent" ]] || { echo "wrong branch"; exit 1; }
L=${LOG_DIR:-/mnt/nvme/duhoekim/logs/robocasa_agent}; mkdir -p $L
RP=/mnt/nvme/duhoekim/envs/robocasa/bin/python
export STARVLA_PYTHON=/mnt/nvme/duhoekim/envs/starVLA/bin/python ROBOCASA_PYTHON=$RP
export HF_HOME=/mnt/nvme/duhoekim/hf_home TRANSFORMERS_CACHE=/mnt/nvme/duhoekim/hf_home/hub WANDB_MODE=online
# one BLAS/OpenMP thread per sim process (otherwise ~127 threads each on the 28-CPU cgroup)
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
STEPS=${STEPS:-30000}; SAVE=${SAVE:-10000}
DS=playground/Datasets; AGENT_RAW=$DS/robocasa_agent50_raw
TASKS=$($RP -c "from examples.simBenchmarks.Robocasa_human50.human50_tasks import AGENT_POC_TASKS as T; print(' '.join(T))" 2>/dev/null | tail -1)
RUNS=(human_smolvla_$((STEPS / 1000))k agent_smolvla_$((STEPS / 1000))k); KINDS=(human agent)
ts() { TZ=Asia/Seoul date +"%Y-%m-%dT%H:%M:%S%z"; }
mark() { echo "$1 $(ts)" | tee -a $L/times.txt; }
mark "pipeline_start tasks=[$TASKS]"

# ---- 1. wait for the texture index of every task (match_textures.py) ----
for t in $TASKS; do
  until $RP -c "import sys; from examples.simBenchmarks.Robocasa_human50.agent_teleop import scene as S; sys.exit(len(S.load_texture_index('$t')) < 50)" 2>/dev/null; do sleep 60; done
done
mark "texture_index_ready"

# ---- 2. record agent demos (rendered, same textures / cameras as the human images) ----
if [[ "${SKIP_COLLECT:-0}" != "1" ]]; then
  for t in $TASKS; do
    out=$($RP -c "from examples.simBenchmarks.Robocasa_human50.agent_teleop import scene as S; from examples.simBenchmarks.Robocasa_human50.human50_tasks import HUMAN50_TASKS as H, HDF5_FILENAME as F; print(S.AGENT_RAW / H['$t'][0] / F)" 2>/dev/null | tail -1)
    [[ -f $out ]] && { echo "[collect] $t exists"; continue; }
    MUJOCO_GL=egl $RP -m examples.simBenchmarks.Robocasa_human50.agent_teleop.collect --task $t --workers ${COLLECT_WORKERS:-20} --attempts ${COLLECT_ATTEMPTS:-10} --gpus ${COLLECT_GPUS:-1} \
      > $L/collect_$t.log 2>&1
    mark "collect_${t}(exit=$?) $(grep -E '^\[' $L/collect_$t.log | tail -1)"
  done
fi

# ---- 3. matched scene lists + LeRobot conversion of both sources ----
$RP - <<EOF 2>/dev/null
import json, h5py
from examples.simBenchmarks.Robocasa_human50.agent_teleop import scene as S
from examples.simBenchmarks.Robocasa_human50.human50_tasks import HUMAN50_TASKS as H, HDF5_FILENAME as F
keep = {}
for t in "$TASKS".split():
    with h5py.File(S.AGENT_RAW / H[t][0] / F, "r") as f:
        agent = {d.decode() for d in f["mask/50_demos"][:]}
    keep[t] = [d for d in S.human_demos(t) if d in agent]
    print(t, len(keep[t]))
(S.AGENT_RAW / "matched_demos.json").write_text(json.dumps(keep, indent=1))
EOF
mark "matched_demos $(python3 -c "import json; d=json.load(open('$AGENT_RAW/matched_demos.json')); print(sum(map(len, d.values())), 'demos', {t: len(v) for t, v in d.items() if len(v) < 50})")"
# every task must have all 50 Human-50 scenes (same count and scenes as Human-50); ALLOW_PARTIAL=1 overrides
if [[ "${ALLOW_PARTIAL:-0}" != "1" ]] && ! python3 -c "import json,sys; d=json.load(open('$AGENT_RAW/matched_demos.json')); sys.exit(any(len(v) < 50 for v in d.values()))"; then
  mark "INCOMPLETE_TASKS -> stop before conversion/training"; exit 1
fi
for src in agent human; do
  if [[ $src == agent ]]; then raw=$AGENT_RAW; out=$DS/robocasa_agent50; else raw=$DS/robocasa_human50_raw; out=$DS/robocasa_human50_matched; fi
  $RP -m examples.simBenchmarks.Robocasa_human50.train_files.convert_human50_to_lerobot --raw-root $raw --out-root $out \
    --tasks $TASKS --demos-json $AGENT_RAW/matched_demos.json --num-workers 15 --overwrite > $L/convert_$src.log 2>&1
  mark "convert_${src}(exit=$?)"
done

# ---- 4. training, both sources concurrently ----
if [[ "${SKIP_TRAIN:-0}" != "1" ]]; then
  mark "train_start"
  for g in 0 1; do
    [[ -f playground/Checkpoints/${RUNS[$g]}/final_model/pytorch_model.pt ]] && continue
    bash examples/simBenchmarks/Robocasa_human50/agent_teleop/train.sh $g ${KINDS[$g]} ${RUNS[$g]} $STEPS $SAVE \
      > $L/train_${KINDS[$g]}.log 2>&1 &
    TP[$g]=$!
  done
  for g in 0 1; do [[ -n "${TP[$g]:-}" ]] && { wait ${TP[$g]}; mark "train_${KINDS[$g]}_end(exit=$?)"; }; done
fi

# ---- 5. evaluation: official protocol, OSMesa, PoC tasks only ----
if [[ "${SKIP_EVAL:-0}" != "1" ]]; then
  mark "eval_start"
  for g in 0 1; do
    CKPT=playground/Checkpoints/${RUNS[$g]}/final_model/pytorch_model.pt
    [[ -f $CKPT ]] || { mark "MISSING_$CKPT"; continue; }
    MUJOCO_GL=osmesa PYOPENGL_PLATFORM=osmesa LP_NUM_THREADS=1 CKPT=$CKPT OUT_DIR=${CKPT%.*}.eval/robocasa_human50_osmesa \
    EVAL_TASKS="$TASKS" SERVER_GPU_IDS=$g RENDER_GPU_IDS=$g SERVERS_PER_GPU=4 BASE_PORT=$((6100 + 100 * g)) EPISODE_SHARDS=2 \
    CLIENT_THREADS=1 SERVER_THREADS=8 N_EPISODES=50 N_ACT=50 SEED=0 MAX_PARALLEL=${MAX_PARALLEL:-24} \
    CLIENT_ARGS="--args.n-video-episodes 1" STARVLA_ENV=/mnt/nvme/duhoekim/envs/starVLA ROBOCASA_ENV=/mnt/nvme/duhoekim/envs/robocasa \
      bash examples/simBenchmarks/Robocasa_human50/eval_files/run_eval.sh all > $L/eval_${KINDS[$g]}.log 2>&1 &
    EP[$g]=$!
    sleep 30
  done
  for g in 0 1; do [[ -n "${EP[$g]:-}" ]] && { wait ${EP[$g]}; mark "eval_${KINDS[$g]}_end(exit=$?)"; }; done
fi
mark "PIPELINE_DONE"
