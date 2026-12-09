"""One-shot SSH helper for :34591 read-only inspection."""
import json
import subprocess
import sys
from pathlib import Path

import paramiko

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from monitor.gpu_monitor import read_credential

CMD = r'''
set -e
echo "=== HOSTNAME ==="; hostname
echo "=== RUNS DIR ==="; ls -la /root/data2/w2s_mvp/runs/adopd_v6_qwen3_32b_bf16_to_8b_3bench/ 2>/dev/null || echo MISSING
echo "=== PROCS ==="; ps -eo pid,comm,args --sort=pid | grep -E "opsd|adopd|hold_gpus|reserve_auto|ray::" | grep -v grep || echo none
echo "=== GPU ==="; nvidia-smi --query-gpu=index,uuid,memory.used,memory.total,utilization.gpu --format=csv,noheader
echo "=== PROCS2 ==="; nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader
'''


def main():
    config = next(c for c in json.loads(Path('monitor/servers.json').read_text(encoding='utf-8-sig')) if c['port'] == 34591)
    server = paramiko.SSHClient()
    server.load_host_keys(str(Path('~/.ssh/known_hosts').expanduser()))
    server.set_missing_host_key_policy(paramiko.RejectPolicy())
    server.connect(config['host'], port=config['port'], username=config['username'], timeout=30,
                   banner_timeout=30, auth_timeout=30, look_for_keys=False, allow_agent=False,
                   password=read_credential(config['credential_file']))
    try:
        i, o, e = server.exec_command(sys.argv[1] if len(sys.argv) > 1 else CMD, timeout=int(sys.argv[2]) if len(sys.argv) > 2 else 120)
        sys.stdout.write(o.read().decode('utf-8', 'replace'))
        err = e.read().decode('utf-8', 'replace')
        if err.strip():
            sys.stderr.write(err)
        sys.exit(o.channel.recv_exit_status())
    finally:
        server.close()


if __name__ == '__main__':
    main()
