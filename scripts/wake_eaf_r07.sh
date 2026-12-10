#!/usr/bin/env bash
set -euo pipefail
root=/root/data2/w2s_mvp
release=$root/releases/eaf_val_3gpu_20261210_r07
run=$root/runs/eaf_val_20261210_r07
export CUDA_VISIBLE_DEVICES='' TMPDIR=$root/tmp/eaf_val_20261210_r07/supervisor
export HF_HOME=$root/cache/huggingface XDG_CACHE_HOME=$root/cache TORCH_HOME=$root/cache/torch
export TMP="$TMPDIR" TEMP="$TMPDIR" PYTHONDONTWRITEBYTECODE=1
mkdir -p -- "$TMPDIR"
cd -- "$release"
entry=("$root/.venv-agentic/bin/python" -B -u "$release/scripts/gpu3_eaf_wave2_first_r07.py")
args=(--teacher-gpu 2 --student-gpus 1,3 --source-r06 "$root/runs/eaf_val_20261210_r06")
while (( $# )); do
    case "$1" in
        --dry-run) dry=1; shift ;;
        --teacher-gpu|--student-gpus|--source-r06) args+=("$1" "${2:?missing option value}"); shift 2 ;;
        *) echo "Unknown option $1" >&2; exit 2 ;;
    esac
done
if [[ ${dry:-0} == 1 ]]; then exec "${entry[@]}" "${args[@]}" --dry-run; fi
mkdir -p -- "$run"
[[ ! -e $run/status.json && ! -e $run/STOP ]] || { echo 'Run already used' >&2; exit 1; }
setsid nohup "${entry[@]}" "${args[@]}" >>"$run/supervisor.log" 2>&1 </dev/null &
printf 'Supervisor PID %s
Health: cat %s/status.json
Logs: tail -F %s/*.log
Stop: touch %s/STOP
' "$!" "$run" "$run" "$run"
