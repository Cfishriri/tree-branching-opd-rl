#!/usr/bin/env bash
set -euo pipefail
root=/root/data2/w2s_mvp
release=$root/releases/eaf_val_3gpu_20261210_r07
run=$root/runs/eaf_val_20261210_r07_gpu0_e_s0
export CUDA_VISIBLE_DEVICES='' TMPDIR=$root/tmp/eaf_val_20261210_r07_gpu0_e_s0/supervisor
export HF_HOME=$root/cache/huggingface XDG_CACHE_HOME=$root/cache TORCH_HOME=$root/cache/torch
export TMP="$TMPDIR" TEMP="$TMPDIR" PYTHONDONTWRITEBYTECODE=1
mkdir -p -- "$TMPDIR"
cd -- "$release"
entry=("$root/.venv-agentic/bin/python" -B -u "$release/scripts/gpu0_eaf_e_parallel_r07.py")
if [[ ${1:-} == --dry-run ]]; then exec "${entry[@]}" --dry-run; fi
mkdir -p -- "$run"
[[ ! -e $run/status.json && ! -e $run/STOP ]] || { echo 'Run already used' >&2; exit 1; }
setsid nohup "${entry[@]}" >>"$run/supervisor.log" 2>&1 </dev/null &
printf 'GPU0 E Supervisor PID %s\nHealth: cat %s/status.json\nLogs: tail -F %s/*.log\nStop: touch %s/STOP\n' "$!" "$run" "$run" "$run"
