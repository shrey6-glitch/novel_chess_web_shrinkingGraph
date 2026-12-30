#!/usr/bin/env bash
# Shrinking-graph game, Qwen3-VL-8B-Instruct, every game capped at 25 moves.
#   sets 1-2: NO memory      (labels shrink_nomem_A, shrink_nomem_B)
#   sets 3-6: WITH memory    (labels shrink_mem_A ... shrink_mem_D; the model's notes restart empty in each set)
# 10 games per set = 60 games in total. A game that reaches 25 moves is recorded as "max_moves_reached"
# (counts as not a win; its margin is the pieces left at that point).
#
# Before starting:  (1) terminal 1: the game server is running  (PORT=5002 python3 server.py)
#                   (2) Ollama is running  (check:  ollama list)
#                   (3) this terminal: virtual environment activated, then:
#                         caffeinate -i bash run_sets_25.sh        (caffeinate stops the Mac sleeping)
#
# Ctrl+C stops the whole script. To carry on after a stop or a stuck set, give the set number to start from:
#                         caffeinate -i bash run_sets_25.sh 4      (skips sets 1-3, starts at set 4)
export OLLAMA_API_KEY="${OLLAMA_API_KEY:-ollama}"
COMMON="--provider openai --model qwen3-vl:8b-instruct --base-url http://localhost:11434/v1 --api-key-env OLLAMA_API_KEY --games 10 --max-moves 25"
START="${1:-1}"
N=0
trap 'echo; echo "Stopped by you (Ctrl+C)."; exit 130' INT

run() {   # run <label> [extra flags]
  label="$1"; shift
  N=$((N + 1))
  if [ "$N" -lt "$START" ]; then echo "(skipping set $N: $label)"; return; fi
  echo; echo "=========== set $N of 6: $label  ($(date '+%H:%M')) ==========="
  python3 llm_player.py $COMMON "$@" --label "$label" || echo "!! set $N ($label) stopped early - see the error above"
}

run shrink_nomem_D
run shrink_nomem_E
run shrink_mem_A  --memory lessons
run shrink_mem_B  --memory lessons
run shrink_mem_C  --memory lessons
run shrink_mem_D  --memory lessons
echo; echo "All sets finished at $(date '+%H:%M')."
