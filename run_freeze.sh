#!/usr/bin/env bash
# Train -> freeze -> test experiment (Paul's design), shrinking-graph game, Qwen3-VL-8B-Instruct, 25-move cap.
#
# EXPERIMENT RUNS (each: train with lessons-memory until the margin over the last 5 games is >= +6,
#   or 20 games max; freeze the latest notes; then play 10 fresh TEST games with only those notes):
#     runs 1-4   freeze_A .. freeze_D      <- do these 4 first as a pilot
#     runs 5-8   freeze_E .. freeze_H
# CONTROLS (10 test games, no training):
#     runs 9-10  ctl_nonotes_A, B          test games with NO notes
#     runs 11-14 ctl_shuf_A .. D           test games with ANOTHER run's frozen notes
#                                          (A uses freeze_B's notes, B uses C's, C uses D's, D uses A's)
#
# Before starting:  (1) terminal 1: game server running   (PORT=5002 python3 server.py)
#                   (2) Ollama running                    (check: ollama list)
#                   (3) this terminal: virtual env activated, then:
#                         caffeinate -i bash run_freeze.sh            (all 14 runs)
#                         caffeinate -i bash run_freeze.sh 1 4        (only runs 1-4 = the pilot)
#                         caffeinate -i bash run_freeze.sh 5 8        (runs 5-8)
#                         caffeinate -i bash run_freeze.sh 9 14       (the controls; needs freeze_A-D to be done)
# Ctrl+C stops the script. A run that crashes is skipped and the script carries on.
export OLLAMA_API_KEY="${OLLAMA_API_KEY:-ollama}"
BASE="--provider openai --model qwen3-vl:8b-instruct --base-url http://localhost:11434/v1 --api-key-env OLLAMA_API_KEY --context game --max-moves 25 --test-games 10"
FROM="${1:-1}"; TO="${2:-14}"; N=0
trap 'echo; echo "Stopped by you (Ctrl+C)."; exit 130' INT

go() {   # go <label> [extra flags]
  label="$1"; shift; N=$((N + 1))
  if [ "$N" -lt "$FROM" ] || [ "$N" -gt "$TO" ]; then return; fi
  echo; echo "=========== run $N of 14: $label  ($(date '+%H:%M')) ==========="
  python3 llm_player.py $BASE "$@" --label "$label" || echo "!! run $N ($label) stopped early - see the error above"
}
notes_of() {   # path of the newest frozen_notes.txt for label freeze_<X>
  d=$(ls -d runs/LLM_freeze_"$1"_* 2>/dev/null | tail -1); echo "$d/frozen_notes.txt"
}
shuf() {   # shuf <label> <letter of the freeze run whose notes to borrow>
  if [ $((N + 1)) -lt "$FROM" ] || [ $((N + 1)) -gt "$TO" ]; then N=$((N + 1)); return; fi
  f=$(notes_of "$2")
  if [ ! -s "$f" ]; then N=$((N + 1)); echo "!! no frozen notes found for freeze_$2 - skipping $1"; return; fi
  go "$1" --max-train-games 0 --notes-file "$f"
}
TRAIN="--memory lessons --train-until-margin 6 --window 5 --max-train-games 20"

for L in A B C D E F G H; do go "freeze_$L" $TRAIN; done
go ctl_nonotes_A --max-train-games 0
go ctl_nonotes_B --max-train-games 0
shuf ctl_shuf_A B
shuf ctl_shuf_B C
shuf ctl_shuf_C D
shuf ctl_shuf_D A
echo; echo "Finished at $(date '+%H:%M').  Analyse with:"
echo "  python3 analyze_freeze.py --freeze 'runs/LLM_freeze_*' --nonotes 'runs/LLM_ctl_nonotes_*' --shuffled 'runs/LLM_ctl_shuf_*' --out freeze_report"
