#!/usr/bin/env bash
set -euo pipefail
root=/root/data2/w2s_mvp
name=eaf_of_gpu3_20261212_r01
release=$root/releases/$name
run=$root/runs/$name
dry_run=0
gpu=3
while (( $# )); do
    case "$1" in
        --dry-run) dry_run=1; shift ;;
        --student-gpu)
            [[ ${2-} == 3 ]] || { echo 'Only GPU 3 is allowed' >&2; exit 2; }
            gpu=$2; shift 2 ;;
        *) echo 'Usage: wake_eaf_of_gpu3_r01.sh [--dry-run] [--student-gpu 3]' >&2; exit 2 ;;
    esac
done
export CUDA_VISIBLE_DEVICES='' TMPDIR=$root/tmp/$name/supervisor
export TMP="$TMPDIR" TEMP="$TMPDIR" PYTHONDONTWRITEBYTECODE=1
export HF_HOME=$root/cache/huggingface XDG_CACHE_HOME=$root/cache TORCH_HOME=$root/cache/torch
cd -- "$release"
entry=("$root/.venv-agentic/bin/python" -B -u "$release/scripts/gpu3_eaf_of_ablation.py" --student-gpu "$gpu")
if (( dry_run )); then exec "${entry[@]}" --dry-run; fi
mkdir -p -- "$TMPDIR" "$run"
[[ ! -e $run/status.json && ! -e $run/STOP ]] || { echo 'Run already used, retry=false' >&2; exit 1; }
setsid nohup "${entry[@]}" >>"$run/supervisor.log" 2>&1 </dev/null &
printf 'Supervisor PID %s\nHealth: cat %s/status.json\nLogs: tail -F %s/supervisor.log %s/OF_s0.log\nStop: touch %s/STOP\n' "$!" "$run" "$run" "$run" "$run"
