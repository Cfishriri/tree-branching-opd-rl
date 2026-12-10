#!/usr/bin/env bash
set -euo pipefail
root=/root/data2/w2s_mvp
name=eaf_fork_grpo_20261210_r01
release=$root/releases/$name
run=$root/runs/$name
export CUDA_VISIBLE_DEVICES='' TMPDIR=$root/tmp/$name/supervisor
export TMP="$TMPDIR" TEMP="$TMPDIR" PYTHONDONTWRITEBYTECODE=1
export HF_HOME=$root/cache/huggingface XDG_CACHE_HOME=$root/cache TORCH_HOME=$root/cache/torch
mkdir -p -- "$TMPDIR"
cd -- "$release"
entry=("$root/.venv-agentic/bin/python" -B -u "$release/scripts/gpu13_eaf_fork_grpo_ablation.py" --teacher-gpu 1 --student-gpu 3)
if (( $# == 1 )) && [[ $1 == --dry-run ]]; then exec "${entry[@]}" --dry-run; fi
(( $# == 0 )) || { echo 'Usage: wake_eaf_fork_grpo_r01.sh [--dry-run]' >&2; exit 2; }
mkdir -p -- "$run"
[[ ! -e $run/status.json && ! -e $run/STOP ]] || { echo 'Run already used, retry=false' >&2; exit 1; }
setsid nohup "${entry[@]}" >>"$run/supervisor.log" 2>&1 </dev/null &
printf 'Supervisor PID %s\nHealth: cat %s/status.json\nLogs: tail -F %s/*.log\nStop: touch %s/STOP\n' "$!" "$run" "$run" "$run"
