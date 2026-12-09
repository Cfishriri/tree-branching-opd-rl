#!/usr/bin/env bash
set -euo pipefail
root=/root/data2/w2s_mvp
release=$root/releases/eaf_val_wave1_20261209_r05
run=$root/runs/eaf_val_20261209_r05
export CUDA_VISIBLE_DEVICES='' TMPDIR=$root/tmp/eaf_val_20261209_r05/supervisor
export HF_HOME="$root/cache/huggingface" XDG_CACHE_HOME="$root/cache" TORCH_HOME="$root/cache/torch"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p -- "$TMPDIR"
py=$root/.venv-agentic/bin/python
entry=$release/scripts/gpu02_eaf_wave1_smoke_and_e.py
dry=0
if [[ ${1:-} == --dry-run ]]; then dry=1; shift; fi
case $# in
  0) args=(--gpus auto);;
  2) if [[ $1 == --wait && $2 == 2 ]]; then args=(--wait-for-gpus 2)
     elif [[ $1 =~ ^[0-9]+$ && $2 =~ ^[0-9]+$ && $1 != "$2" ]]; then args=(--gpus "$1,$2")
     else echo 'Expected two different GPU indices or --wait 2' >&2; exit 2; fi;;
  *) echo 'Usage: wake_eaf_r05.sh [--dry-run] [GPU_A GPU_B | --wait 2]' >&2; exit 2;;
esac
cd -- "$release"
"$py" -B -u "$entry" --dry-run "${args[@]}"
(( dry == 0 )) || exit 0
mkdir -p -- "$run"
[[ ! -e $run/STOP && ! -e $run/status.json ]] || { echo 'Existing run or STOP; retry=false' >&2; exit 1; }
setsid nohup "$py" -B -u "$entry" "${args[@]}" >>"$run/supervisor.log" 2>&1 </dev/null &
printf 'Supervisor PID %s\nHealth: cat %s/status.json\nLogs: tail -F %s/supervisor.log %s/*.log\nStop: touch %s/STOP\n' "$!" "$run" "$run" "$run" "$run"

