#!/usr/bin/env bash
set -euo pipefail
root=/root/data2/w2s_mvp
name=w2s_wave2_jban_20261216_r01
release=$root/releases/$name
run=$root/runs/$name
[[ $(hostname) == cs-c58a3-afbe0-server && $(realpath "${BASH_SOURCE[0]}") == "$release/scripts/wake_w2s_wave2_jban_r01.sh" ]]
export VLLM_USE_FLASHINFER_SAMPLER=0
export PATH="/root/data2/w2s_mvp/.venv-agentic/bin:/root/data2/zhangminyu/miniconda3/envs/zmy-oprd/bin:$PATH"
command -v ninja >/dev/null
export CUDA_VISIBLE_DEVICES='' TMPDIR=$root/tmp/$name/supervisor
export TMP="$TMPDIR" TEMP="$TMPDIR" PYTHONDONTWRITEBYTECODE=1
export HF_HOME=$root/cache/w2s_delta_v1/hf XDG_CACHE_HOME=$TMPDIR/cache TORCH_HOME=$TMPDIR/torch
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export VLLM_USE_V1=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export VLLM_CACHE_ROOT=$TMPDIR/vllm VLLM_CONFIG_ROOT=$TMPDIR/config VLLM_WORKER_MULTIPROC_METHOD=spawn
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
mkdir -p -- "$TMPDIR"
cd -- "$release"
entry=("$root/.venv-agentic/bin/python" -B -u "$release/scripts/w2s_wave2_queue.py" --gpus 0 1 2 3)
if (( $# == 1 )) && [[ $1 == --dry-run ]]; then exec "${entry[@]}" --dry-run; fi
if (( $# != 0 )); then echo 'Usage: wake_w2s_wave2_jban_r01.sh [--dry-run]' >&2; exit 2; fi
mkdir -- "$run" || { echo 'Run exists; no automatic retry' >&2; exit 1; }
setsid nohup "${entry[@]}" >>"$run/supervisor.log" 2>&1 </dev/null &
printf 'Supervisor PID %s\nHealth cat %s/status.json\nLogs tail -F %s/*.log\nReport cat %s/report.md\nStop touch %s/STOP\n' "$!" "$run" "$run" "$run" "$run"
