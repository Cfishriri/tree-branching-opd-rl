#!/usr/bin/env bash
set -euo pipefail
root=/root/data2/w2s_mvp
name=epistemic_vcap_20261213_r01
release=$root/releases/$name
run=$root/runs/$name
export CUDA_VISIBLE_DEVICES='' TMPDIR=$root/tmp/$name/supervisor
export TEMP="$TMPDIR" TMP="$TMPDIR" PYTHONDONTWRITEBYTECODE=1
export HF_HOME=$root/cache/huggingface XDG_CACHE_HOME=$root/cache TORCH_HOME=$root/cache/torch
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false
mkdir -p -- "$TMPDIR"
cd -- "$release"
entry=("$root/.venv-agentic/bin/python" -B -u "$release/scripts/gpu01_epistemic_vcap_queue.py" --gpus 0 1)
if (( $# == 1 )) && [[ $1 == --dry-run ]]; then exec "${entry[@]}" --dry-run; fi
(( $# == 0 )) || { echo 'Usage: wake_epistemic_vcap_r01.sh [--dry-run]' >&2; exit 2; }
mkdir -- "$run" || { echo 'Run already exists, retry=false' >&2; exit 1; }
setsid nohup "${entry[@]}" >>"$run/supervisor.log" 2>&1 </dev/null &
printf 'Supervisor PID %s\nHealth cat %s/status.json\nLogs tail -F %s/*.log\nStop touch %s/STOP\n' "$!" "$run" "$run" "$run"
