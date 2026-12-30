#!/usr/bin/env bash
# Dedicated 4-GPU instances only. Never put credentials in arguments or tracing output.
set +x
set -euo pipefail
umask 077
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
py=${PYTHON:-python3}
command -v "$py" >/dev/null || { echo 'Python 3.11+ required; check instance billing.' >&2; exit 2; }
if [[ ${1:-} == --help || ${1:-} == -h ]]; then exec "$py" -B scripts/vast_r1_7b_runner.py --help; fi
# The argument parser generates exactly one run ID. No environment dump, eval or secret-bearing CLI.
settings=$("$py" -B - "$@" <<'PY'
import os, sys
if sys.version_info < (3, 11):
    sys.exit('Python 3.11+ required; check instance billing.')
from scripts.vast_r1_7b_runner import parse, instance_id
args = parse()
if not args.dry_run and args.auto_action != 'none':
    if not os.environ.get('VAST_API_KEY'):
        sys.exit('Automatic shutdown unavailable: inject VAST_API_KEY before launch or stop the instance now.')
    instance_id(args.instance_id)
if not args.dry_run and (args.no_upload or not os.environ.get('HF_TOKEN')):
    print('Private archive disabled; retaining local evidence only.', file=sys.stderr)
print(args.work_root, args.run_id, int(args.dry_run), args.mode, args.auto_action, sep='\n')
PY
)
mapfile -t opts <<<"$settings"
[[ ${#opts[@]} == 5 ]] || exit 2
work=${opts[0]}; id=${opts[1]}; dry=${opts[2]}
log="$work/logs/$id.log"
export TMPDIR="$work/tmp/$id" HF_HUB_ENABLE_HF_TRANSFER=1 VLLM_USE_FLASHINFER_SAMPLER=0
mkdir -p -- "$TMPDIR" "$work/logs"
# Dependency failures are handled inside the protected runner so they still trigger the finalizer.
nohup "$py" -B -u scripts/vast_r1_7b_runner.py "$@" --run-id "$id" >>"$log" 2>&1 </dev/null &
pid=$!
printf 'run_id=%s pid=%s\nhealth: cat %q\nlogs: tail -F %q\nmanual-stop: kill -TERM %s\n' \
    "$id" "$pid" "$work/runs/$id/status.json" "$log" "$pid"
if [[ ${opts[3]} == daily24 ]]; then
    printf 'daily24 power=%s; capacity: cat %q\nstages: ls -lt %q\n' "${opts[4]}" \
        "$work/runs/${id}_cap/status.json" "$work/control/$id/stages"
    printf 'Stage 4 override before @4 finishes: continue_100 | eval_at8 | stop -> %q\n' "$work/STAGE4_OVERRIDE.txt"
    [[ ! -f $work/STAGE4_OVERRIDE.txt ]] || echo 'WARNING: existing override takes priority over the @4 decision.'
fi
if [[ $dry == 1 ]]; then
    echo 'Dry run: no training and NO automatic power action. Check billing when finished.'
    wait "$pid" || { tail -n 12 "$log"; exit 1; }
    tail -n 2 "$log"
else
    printf 'receipt: cat %q\n' "$work/control/$id/final/vast_run_receipt.json"
fi
