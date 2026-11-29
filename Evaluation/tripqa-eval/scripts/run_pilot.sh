#!/usr/bin/env bash
# Pilot run: N whole itineraries per split (default 10, about 2,100 questions).
# Checks prompts, parsing, context length, throughput and the judge before the
# full run spends GPU hours. Safe to re-run: finished items are skipped.
#
#   bash scripts/run_pilot.sh
#   CONFIG=configs/thinking.yaml RUN=pilot_think bash scripts/run_pilot.sh
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG=${CONFIG:-configs/default.yaml}
RUN=${RUN:-pilot}
PER_SPLIT=${PER_SPLIT:-10}
SUBSET=${SUBSET:-subsets/pilot.txt}
mkdir -p logs

echo "== 1/7 data and prompt-length check"
python -m tripqa_eval check --config "$CONFIG" | tee "logs/${RUN}_check.json"

if [ ! -f "$SUBSET" ]; then
  echo "== 2/7 sampling $PER_SPLIT itineraries per split -> $SUBSET"
  python -m tripqa_eval sample --config "$CONFIG" --per-split "$PER_SPLIT" --out "$SUBSET"
else
  echo "== 2/7 using existing $SUBSET"
fi

echo "== 3/7 answers"
python -m tripqa_eval generate --config "$CONFIG" --run-name "$RUN" --subset "$SUBSET" 2>&1 | tee "logs/${RUN}_generate.log"
echo "== 4/7 intent probe"
python -m tripqa_eval intent   --config "$CONFIG" --run-name "$RUN" --subset "$SUBSET" 2>&1 | tee "logs/${RUN}_intent.log"
echo "== 5/7 judge"
python -m tripqa_eval judge    --config "$CONFIG" --run-name "$RUN" --subset "$SUBSET" 2>&1 | tee "logs/${RUN}_judge.log"
echo "== 6/7 score"
python -m tripqa_eval score    --config "$CONFIG" --run-name "$RUN" --subset "$SUBSET"
echo "== 7/7 blind sheet for human grading (judge validation)"
python -m tripqa_eval label-sheet --config "$CONFIG" --run-name "$RUN" --subset "$SUBSET" --per-category 20

echo
echo "Done. Read outputs/$RUN/report/report.md and outputs/$RUN/run_stats.jsonl (items/s)."
echo "Fill in outputs/$RUN/human_labels.csv, then run:"
echo "  python -m tripqa_eval agreement --config $CONFIG --run-name $RUN --labels outputs/$RUN/human_labels.csv"
