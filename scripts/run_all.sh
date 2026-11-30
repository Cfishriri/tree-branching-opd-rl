#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv/bin/activate
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
STRONG_MODEL="${STRONG_MODEL:-Qwen/Qwen2.5-3B-Instruct}"
WEAK_MODEL="${WEAK_MODEL:-Qwen/Qwen2.5-0.5B-Instruct}"
TOTAL_TOKENS="${TOTAL_TOKENS:-131072}"
EVAL_EVERY="${EVAL_EVERY:-32768}"
EVAL_SIZE="${EVAL_SIZE:-64}"
MAX_NEW="${MAX_NEW:-512}"
SEEDS="${SEEDS:-42}"
METHODS="${METHODS:-grpo random weak}"
read -r -a GPU_IDS <<< "${GPUS:-0 1}"
RUN_DIR="${RUN_DIR:-runs/pilot_$(date +%Y%m%d_%H%M%S)}"
if [[ -e "$RUN_DIR" ]]; then
    echo "Refusing to overwrite $RUN_DIR" >&2
    exit 1
fi
mkdir -p "$RUN_DIR"
nvidia-smi > "$RUN_DIR/nvidia-smi.txt"
python -m pip freeze > "$RUN_DIR/environment.txt"
python -m w2s.prepare --strong-model "$STRONG_MODEL" --weak-model "$WEAK_MODEL" --output "$RUN_DIR/revisions.json"
STRONG_REV=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["strong_revision"])' "$RUN_DIR/revisions.json")
WEAK_REV=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["weak_revision"])' "$RUN_DIR/revisions.json")
DATA_REV=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["data_revision"])' "$RUN_DIR/revisions.json")
pids=()
slot=0
wait_batch() {
    local failed=0
    for pid in "${pids[@]}"; do
        wait "$pid" || failed=1
    done
    pids=()
    slot=0
    if [[ "$failed" -ne 0 ]]; then
        echo "A run failed. Inspect logs in $RUN_DIR; no automatic retry." >&2
        exit 1
    fi
}
for seed in $SEEDS; do
    for method in $METHODS; do
        echo "Starting $method seed=$seed on GPU ${GPU_IDS[$slot]}; log: $RUN_DIR/${method}_${seed}.log"
        CUDA_VISIBLE_DEVICES="${GPU_IDS[$slot]}" python -m w2s.train --method "$method" --seed "$seed" \
            --strong-model "$STRONG_MODEL" --weak-model "$WEAK_MODEL" \
            --strong-revision "$STRONG_REV" --weak-revision "$WEAK_REV" --data-revision "$DATA_REV" \
            --total-tokens "$TOTAL_TOKENS" --eval-every-tokens "$EVAL_EVERY" --eval-size "$EVAL_SIZE" \
            --max-new-tokens "$MAX_NEW" --eval-max-new-tokens "$MAX_NEW" \
            --output "$RUN_DIR/$method/seed_$seed" > "$RUN_DIR/${method}_${seed}.log" 2>&1 &
        pids+=("$!")
        slot=$((slot + 1))
        if [[ "$slot" -eq "${#GPU_IDS[@]}" ]]; then
            wait_batch
        fi
    done
done
wait_batch
python -m w2s.plot --root "$RUN_DIR"
echo "Completed: $RUN_DIR"
