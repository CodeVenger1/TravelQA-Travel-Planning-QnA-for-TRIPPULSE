#!/usr/bin/env bash
# Full run. Resumable: if it stops, run it again.
#
# Default: the 20K evaluation set in subsets/eval_20k.txt. SUBSET= (empty) runs every question.
#
# One GPU:            bash scripts/run_full.sh
# 4 GPUs, 9B model:   GEN_PROCS=4 bash scripts/run_full.sh            (one engine per GPU)
# Judge needs 2 GPUs: JUDGE_PROCS=2 JUDGE_GPUS_PER_PROC=2 bash scripts/run_full.sh
#                     (also set judge.tensor_parallel_size: 2 in the config)
#
# Run it inside tmux or with nohup so an ssh drop does not kill it:
#   nohup bash scripts/run_full.sh > logs/full.out 2>&1 &
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG=${CONFIG:-configs/default.yaml}
RUN=${RUN:-}                     # empty: use run_name from the config
GEN_PROCS=${GEN_PROCS:-1}
GEN_GPUS_PER_PROC=${GEN_GPUS_PER_PROC:-1}
JUDGE_PROCS=${JUDGE_PROCS:-1}
JUDGE_GPUS_PER_PROC=${JUDGE_GPUS_PER_PROC:-1}
SKIP_INTENT=${SKIP_INTENT:-0}
PILOT=${PILOT:-subsets/pilot.txt}
SUBSET=${SUBSET-subsets/eval_20k.txt}
EXCLUDE=${EXCLUDE:-}             # e.g. subsets/try21.txt: items looked at while fixing prompts
mkdir -p logs

RUN_ARGS=()
[ -n "$RUN" ] && RUN_ARGS=(--run-name "$RUN")
[ -n "$SUBSET" ] && RUN_ARGS+=(--subset "$SUBSET")

# run_stage <stage> <procs> <gpus_per_proc>
run_stage() {
  local stage=$1 procs=$2 per=$3
  if [ "$procs" -le 1 ]; then
    python -m tripqa_eval "$stage" --config "$CONFIG" ${RUN_ARGS[@]+"${RUN_ARGS[@]}"} 2>&1 | tee "logs/${stage}.log"
    return
  fi
  local pids=()
  for ((i = 0; i < procs; i++)); do
    local first=$((i * per))
    local gpus
    gpus=$(seq -s, "$first" $((first + per - 1)))
    echo "   shard $i/$procs on GPU(s) $gpus -> logs/${stage}.shard$i.log"
    CUDA_VISIBLE_DEVICES=$gpus python -m tripqa_eval "$stage" --config "$CONFIG" ${RUN_ARGS[@]+"${RUN_ARGS[@]}"} \
      --shard "$i/$procs" > "logs/${stage}.shard$i.log" 2>&1 &
    pids+=($!)
  done
  local failed=0
  for pid in "${pids[@]}"; do wait "$pid" || failed=1; done
  if [ "$failed" -ne 0 ]; then
    echo "a $stage shard failed; see logs/${stage}.shard*.log, fix, and re-run this script" >&2
    exit 1
  fi
}

echo "== check";    python -m tripqa_eval check --config "$CONFIG" ${SUBSET:+--subset "$SUBSET"} | tee logs/check.json
echo "== generate"; run_stage generate "$GEN_PROCS" "$GEN_GPUS_PER_PROC"
if [ "$SKIP_INTENT" != "1" ]; then
  echo "== intent"; run_stage intent "$GEN_PROCS" "$GEN_GPUS_PER_PROC"
fi
echo "== judge";    run_stage judge "$JUDGE_PROCS" "$JUDGE_GPUS_PER_PROC"
echo "== score (all items)"
python -m tripqa_eval score --config "$CONFIG" ${RUN_ARGS[@]+"${RUN_ARGS[@]}"} ${EXCLUDE:+--exclude-subset "$EXCLUDE"}
if [ -z "$SUBSET" ] && [ -f "$PILOT" ]; then
  # the 20K set already excludes the pilot; on the full set, report without it too
  echo "== score (pilot itineraries left out)"
  OUT=$(python - "$CONFIG" "${RUN:-}" <<'PY'
import sys
from tripqa_eval.config import load_config
cfg = load_config(sys.argv[1], [], sys.argv[2] or None)
print(cfg.run_dir / "report_excluding_pilot")
PY
)
  python -m tripqa_eval score --config "$CONFIG" ${RUN_ARGS[@]+"${RUN_ARGS[@]}"} --exclude-subset "$PILOT" --out-dir "$OUT"
fi
echo "Done. Main report: outputs/<run_name>/report/report.md"
