"""Deploy one bounded GPU holder through the configured new-server connection."""
import datetime as dt
import json
from pathlib import Path
import shlex
import sys

from monitor.gpu_monitor import Server


config = next(c for c in json.loads(Path('monitor/servers.json').read_text(encoding='utf-8')) if c['port'] == 34591)
server = Server(config)
server.connect()
try:
    if len(sys.argv) > 1:
        run = sys.argv[1]
        if not run.startswith('/root/data2/w2s_mvp/runs/gpu_hold_qwen_'):
            raise ValueError('Holder run path required')
        command = 'cat ' + shlex.quote(run + '/status.json') + '; tail -8 ' + shlex.quote(run + '/holder.log')
        command += '; nvidia-smi --id=0 --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv,noheader'
        command += '; nvidia-smi --id=0 --query-compute-apps=pid,used_memory --format=csv,noheader'
        _, out, err = server.client.exec_command(command, timeout=20)
        print(out.read().decode()); print(err.read().decode())
    else:
        _, out, _ = server.client.exec_command('hostname; readlink -f /root/data2/w2s_mvp', timeout=15)
        if out.read().decode().splitlines() != ['cs-c58a3-afbe0-server', '/root/data2/w2s_mvp']:
            raise ValueError('New-server identity/project path mismatch')
        script = Path('scripts/gpu_hold_qwen.py').read_text(encoding='utf-8')
        compile(script, 'gpu_hold_qwen.py', 'exec')
        name = 'gpu_hold_qwen_' + dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime('%Y%m%d_%H%M%S')
        root = '/root/data2/w2s_mvp'
        release = root + '/releases/' + name
        run = root + '/runs/' + name
        sftp = server.client.open_sftp()
        sftp.mkdir(release); sftp.mkdir(run)
        with sftp.open(release + '/gpu_hold_qwen.py', 'w') as handle:
            handle.write(script)
        sftp.close()
        remote = r'''import os, pathlib, subprocess, json
root=pathlib.Path('/root/data2/w2s_mvp')
release=pathlib.Path(RELEASE)
run=pathlib.Path(RUN)
script=release/'gpu_hold_qwen.py'
compile(script.read_text(),str(script),'exec')
for relative in ['tmp','cache','cache/huggingface','cache/torch']:
 (run/relative).mkdir(parents=True,exist_ok=True)
env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',HF_HOME=str(run/'cache/huggingface'),XDG_CACHE_HOME=str(run/'cache'),TORCH_HOME=str(run/'cache/torch'),TMPDIR=str(run/'tmp'))
with (run/'holder.log').open('w') as log:
 process=subprocess.Popen([str(root/'.venv-agentic/bin/python'),'-B','-u',str(script),'--model','/public/huggingface-models/Qwen/Qwen3-8B','--run-dir',str(run)],cwd=str(root),env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
(run/'pid').write_text(str(process.pid)+'\n')
print(json.dumps(dict(pid=process.pid,run=str(run),release=str(release))))
'''.replace('RELEASE', repr(release)).replace('RUN', repr(run))
        _, out, err = server.client.exec_command('python3 -', timeout=20)
        out.channel.sendall(remote.encode()); out.channel.shutdown_write()
        print(out.read().decode()); print(err.read().decode())
        if out.channel.recv_exit_status():
            raise RuntimeError('Deployment failed; no automatic retry')
finally:
    server.close()
