#!/usr/bin/env bash
set -euo pipefail
root=/root/data2/w2s_mvp
release=$root/releases/3bench_ablations_20261210_r05
run=$root/runs/3bench_ablations_20261210_r05
guard=$root/runs/eaf_val_20261210_r06
export CUDA_VISIBLE_DEVICES='' TMPDIR=$root/tmp/3bench_ablations_20261210_r05/supervisor
export JAVA_HOME="$root/tools/jdk" PATH="$root/tools/jdk/bin:$PATH"
export HF_HOME="$root/cache/huggingface" XDG_CACHE_HOME="$root/cache" TORCH_HOME="$root/cache/torch"
export TMP="$TMPDIR" TEMP="$TMPDIR"
mkdir -p -- "$TMPDIR"
py=$root/.venv-agentic/bin/python
entry=$release/scripts/gpu_any2_3bench_ablations_r03.py
dry=0
if [[ ${1:-} == --dry-run ]]; then dry=1; shift; fi
case $# in
  0) args=(--gpus 1,3 --wait-for-gpus 2 --guard-run "$guard");;
  2) if [[ $1 == --wait && $2 == 2 ]]; then args=(--gpus 1,3 --wait-for-gpus 2 --guard-run "$guard")
     elif [[ $1 =~ ^[0-9]+$ && $2 =~ ^[0-9]+$ && $1 != "$2" ]]; then args=(--gpus "$1,$2" --wait-for-gpus 2 --guard-run "$guard")
     else echo 'Expected two different GPU indices or --wait 2' >&2; exit 2; fi;;
  *) echo 'Usage: wake_3bench_ablations_r03.sh [--dry-run] [GPU_T GPU_S | --wait 2]' >&2; exit 2;;
esac
cd -- "$release"
"$py" -B -u "$entry" --dry-run "${args[@]}"
(( dry == 0 )) || exit 0
mkdir -p -- "$run"
[[ ! -e $run/STOP && ! -e $run/status.json ]] || { echo 'Existing run or STOP; retry=false' >&2; exit 1; }
setsid nohup "$py" -B -u "$entry" "${args[@]}" >>"$run/chain.log" 2>&1 </dev/null &
printf 'Supervisor PID %s\nHealth: cat %s/status.json\nLogs: tail -F %s/chain.log %s/*.log\nStop: touch %s/STOP\n' "$!" "$run" "$run" "$run" "$run"
