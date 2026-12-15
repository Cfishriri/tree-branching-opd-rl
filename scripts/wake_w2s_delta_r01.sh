#!/usr/bin/env bash
set -euo pipefail
root=/root/data2/w2s_mvp
name=w2s_delta_v1_20261215_r01
release=$root/releases/$name
run=$root/runs/$name
[[ $(hostname) == cs-c58a3-afbe0-server && $(realpath "${BASH_SOURCE[0]}") == "$release/scripts/wake_w2s_delta_r01.sh" ]]
export CUDA_VISIBLE_DEVICES='' TMPDIR=$root/tmp/$name/supervisor
export TEMP="$TMPDIR" TMP="$TMPDIR" PYTHONDONTWRITEBYTECODE=1
export HF_HOME=$root/cache/w2s_delta_v1/hf XDG_CACHE_HOME=$root/cache TORCH_HOME=$root/cache/torch
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
mkdir -p -- "$TMPDIR"
cd -- "$release"
entry=("$root/.venv-agentic/bin/python" -B -u "$release/scripts/w2s_delta_queue.py" --gpus 0 1 2 3)
if (( $# == 1 )) && [[ $1 == --dry-run ]]; then exec "${entry[@]}" --dry-run; fi
if (( $# == 1 )) && [[ $1 == --resume ]]; then
    test -f "$run/status.json"
    entry+=(--resume)
elif (( $# == 0 )); then
    mkdir -- "$run" || { echo 'Run exists, no automatic retries' >&2; exit 1; }
else
    echo 'Usage: wake_w2s_delta_r01.sh [--dry-run|--resume]' >&2
    exit 2
fi
setsid nohup "${entry[@]}" >>"$run/supervisor.log" 2>&1 </dev/null &
printf 'Supervisor PID %s\nHealth cat %s/status.json\nLogs tail -F %s/*.log\nStop touch %s/STOP\n' "$!" "$run" "$run" "$run"
