"""Temporarily keep an offline Qwen model resident on idle physical GPU 0."""
import argparse
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import threading
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', required=True)
    parser.add_argument('--run-dir', required=True)
    args = parser.parse_args()
    root = Path('/root/data2/w2s_mvp')
    run = Path(args.run_dir).resolve()
    model_path = Path(args.model).resolve()
    if socket.gethostname() != 'cs-c58a3-afbe0-server' or root / 'runs' not in run.parents:
        raise ValueError('New-server identity/run path mismatch')
    if not run.is_dir() or not model_path.is_dir():
        raise ValueError('Existing run directory and local model required')
    started = time.time()
    deadline = started + 1200
    beijing = dt.timezone(dt.timedelta(hours=8))
    state = dict(pid=os.getpid(), model=str(model_path), started_at=dt.datetime.fromtimestamp(started, beijing).isoformat(),
                 deadline=dt.datetime.fromtimestamp(deadline, beijing).isoformat())

    def save(status, **extra):
        state.update(status=status, **extra)
        temp = run / 'status.json.tmp'
        temp.write_text(json.dumps(state, indent=2), encoding='utf-8')
        temp.replace(run / 'status.json')
        print(json.dumps(state), flush=True)

    def release(reason):
        save('released', reason=reason, released_at=dt.datetime.now(beijing).isoformat())
        os._exit(0)

    signal.signal(signal.SIGTERM, lambda *_: release('SIGTERM'))
    signal.signal(signal.SIGINT, lambda *_: release('SIGINT'))

    def watchdog():
        while time.time() < deadline:
            if (run / 'RELEASE').exists():
                release('release_marker')
            time.sleep(min(1, max(0, deadline - time.time())))
        release('20_minute_deadline')

    threading.Thread(target=watchdog, daemon=True).start()
    try:
        gpu = subprocess.check_output(['nvidia-smi', '--id=0',
            '--query-gpu=uuid,memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True).strip().split(',')
        uuid, used, utilization = [part.strip() for part in gpu]
        lock_path = root / 'deployment/locks' / (uuid + '.lock')
        lock = lock_path.open('a+')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        processes = subprocess.check_output(['nvidia-smi', '--id=0',
            '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip()
        final = subprocess.check_output(['nvidia-smi', '--id=0',
            '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True).strip().split(',')
        if processes or int(used) > 256 or int(utilization) > 2 or int(final[0]) > 256 or int(final[1]) > 2:
            raise RuntimeError('GPU0 is busy; no launch or retry')
        os.environ.update(CUDA_VISIBLE_DEVICES=uuid, HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
            HF_HOME=str(run / 'cache/huggingface'), XDG_CACHE_HOME=str(run / 'cache'),
            TORCH_HOME=str(run / 'cache/torch'), TMPDIR=str(run / 'tmp'), PYTHONDONTWRITEBYTECODE='1')
        (run / 'tmp').mkdir(exist_ok=True)
        save('loading', gpu_uuid=uuid, lock_path=str(lock_path))
        import torch
        from transformers import AutoModelForCausalLM
        model = AutoModelForCausalLM.from_pretrained(str(model_path), local_files_only=True,
            torch_dtype=torch.bfloat16, device_map={'': 'cuda:0'}).eval()
        torch.cuda.synchronize()
        save('holding', allocated_mib=round(torch.cuda.memory_allocated() / 2**20, 1),
             loaded_at=dt.datetime.now(beijing).isoformat(), parameters=sum(p.numel() for p in model.parameters()))
        while True:
            time.sleep(1)
    except Exception as error:
        save('failed', error=type(error).__name__ + ': ' + str(error))
        raise


if __name__ == '__main__':
    main()
