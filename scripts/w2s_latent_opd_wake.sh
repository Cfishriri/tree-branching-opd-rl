#!/usr/bin/env bash
# Stage as scripts/w2s_latent_opd_wake.sh; a root wake.sh symlink is also supported.
set -euo pipefail
umask 077
self=$(readlink -f -- "${BASH_SOURCE[0]}")
RELEASE_ROOT=$(cd -- "$(dirname -- "$self")/.." && pwd -P)
PROJECT_ROOT=$RELEASE_ROOT
if [[ $(basename -- "$(dirname -- "$RELEASE_ROOT")") == releases ]]; then
    PROJECT_ROOT=$(cd -- "$RELEASE_ROOT/../.." && pwd -P)
fi
case "$PROJECT_ROOT" in /|/tmp|/tmp/*) echo 'Unsafe project root' >&2; exit 2 ;; esac
export PYTHONPATH="$RELEASE_ROOT${PYTHONPATH:+:$PYTHONPATH}"
venv_bin="$PROJECT_ROOT/.venv-agentic/bin"
export PATH="$venv_bin:$PATH"
fallback=/root/data2/zhangminyu/miniconda3/envs/zmy-oprd/bin
if ! command -v ninja >/dev/null && [[ -x $fallback/ninja ]]; then
    export PATH="$venv_bin:$fallback:$PATH"
fi
if ninja=$(command -v ninja) && [[ -x $ninja ]]; then
    export PATH="$venv_bin:$(dirname -- "$ninja"):$PATH"
fi
python="$venv_bin/python"
[[ -x $python ]] || { echo 'Missing project interpreter' >&2; exit 2; }
export PYTHONDONTWRITEBYTECODE=1 CUDA_DEVICE_ORDER=PCI_BUS_ID
export VLLM_USE_V1=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 VLLM_USE_FLASHINFER_SAMPLER=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
role=launch
case "${1:-}" in launch|health|logs|stop) role=$1; shift ;; esac
args=("$@")
protocol='' mode=shared gpus='' tier='' dry=0
while (($#)); do
    case "$1" in
        --protocol) protocol=${2:?missing protocol}; shift 2 ;;
        --cluster-mode) mode=${2:?missing mode}; shift 2 ;;
        --gpus) gpus=${2:?missing GPUs}; shift 2 ;;
        --tier) tier=${2:?missing tier}; shift 2 ;;
        --dry-run) dry=1; shift ;;
        --resume) shift ;;
        *) echo 'Unknown wake argument' >&2; exit 2 ;;
    esac
done
[[ -f $protocol ]] || { echo 'Missing protocol' >&2; exit 2; }
export CUDA_VISIBLE_DEVICES=""
run=$("$python" -B -I -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf8"))["run_id"])' "$protocol")
[[ $run =~ ^[A-Za-z0-9_-][A-Za-z0-9_.-]*$ ]] || { echo 'Invalid run ID' >&2; exit 2; }
export TMPDIR="$PROJECT_ROOT/tmp/$run/$role"
export TMP="$TMPDIR" TEMP="$TMPDIR"
export VLLM_CACHE_ROOT="$TMPDIR/vllm" VLLM_CONFIG_ROOT="$TMPDIR/config"
export HF_HOME="$TMPDIR/hf" TORCH_HOME="$TMPDIR/torch" TORCHINDUCTOR_CACHE_DIR="$TMPDIR/inductor"
export TRITON_CACHE_DIR="$TMPDIR/triton" XDG_CACHE_HOME="$TMPDIR/xdg" CUDA_CACHE_PATH="$TMPDIR/cuda"
export HF_HUB_CACHE="$HF_HOME/hub" TRANSFORMERS_CACHE="$HF_HOME/hub"
for dir in "$TMPDIR" "$VLLM_CACHE_ROOT" "$VLLM_CONFIG_ROOT" "$HF_HUB_CACHE" "$TORCH_HOME" \
           "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$XDG_CACHE_HOME" "$CUDA_CACHE_PATH"; do
    [[ $(realpath -m -- "$dir") == "$dir" ]] || { echo 'Redirected work path' >&2; exit 2; }
    mkdir -p -- "$dir"
done
if ((dry)); then
    exec "$python" -B "$RELEASE_ROOT/scripts/w2s_latent_opd_preflight.py" \
        --release-root "$RELEASE_ROOT" --manifest "$RELEASE_ROOT/release.json" --protocol "$protocol" \
        --cluster-mode "$mode" --gpus "$gpus" --tier "$tier" --require-vllm --json
fi
if [[ $role == launch ]]; then
    command -v ninja >/dev/null || { echo 'Missing ninja' >&2; exit 2; }
    log="$TMPDIR/supervisor.log"
    setsid nohup "$python" -B -u "$RELEASE_ROOT/scripts/w2s_latent_opd_queue.py" launch "${args[@]}" \
        >>"$log" 2>&1 </dev/null &
    printf 'Supervisor PID %s (verify status; not a training receipt)\n' "$!"
    printf 'Health: bash %q health --protocol %q\n' "$self" "$protocol"
    printf 'Logs: bash %q logs --protocol %q\nStartup: tail -F %q\n' "$self" "$protocol" "$log"
    printf 'Stop: bash %q stop --protocol %q\n' "$self" "$protocol"
    exit 0
fi
exec "$python" -B -P -m w2s.latent_opd.launch "$role" "${args[@]}"
