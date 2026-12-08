"""Live, read-only dashboard for the two configured GPU servers."""
import argparse
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
from contextlib import nullcontext
import datetime as dt
import json
import logging
import os
from pathlib import Path
import re
import socket
import subprocess
import time

HERE = Path(__file__).resolve().parent
BEIJING = dt.timezone(dt.timedelta(hours=8))


def now_text():
    return dt.datetime.now(BEIJING).isoformat(timespec='seconds')


def clean(value):
    return re.sub(r'[\x00-\x1f\x7f-\x9f]', ' ', str(value))


def read_credential(path):
    """Decrypt only in this Windows user's context; never emit the secret."""
    if os.name != 'nt':
        raise RuntimeError('Windows DPAPI required')
    env = dict(os.environ, GPU_MONITOR_CREDENTIAL_PATH=str(Path(path).expanduser()))
    script = ("$ErrorActionPreference='Stop'; "
              "[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false); "
              "$c=Import-Clixml -LiteralPath $env:GPU_MONITOR_CREDENTIAL_PATH; "
              "[Console]::Write($c.GetNetworkCredential().Password)")
    result = subprocess.run(['powershell.exe', '-NoProfile', '-NonInteractive', '-Command', script],
                            env=env, capture_output=True, timeout=10,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    if result.returncode or not result.stdout:
        raise RuntimeError('Credential decryption failed')
    return result.stdout.decode('utf-8-sig')


def error_message(error):
    # Exception text / remote stderr may contain sensitive data; do not display it.
    name = type(error).__name__
    if name == 'AuthenticationException':
        return 'SSH 认证失败，请检查密钥或加密凭据'
    if name == 'BadHostKeyException' or name == 'SSHException':
        return 'SSH 校验或连接失败，请检查 known_hosts 和服务器状态'
    if isinstance(error, (TimeoutError, socket.timeout)):
        return '连接或采集超时；下一轮自动重试'
    if isinstance(error, OSError):
        return '网络、文件或 SSH 连接失败；下一轮自动重试'
    return '采集失败，请检查 Python、nvidia-smi 和本地凭据；下一轮重试'


class Server:
    def __init__(self, config):
        self.config = config
        self.client = None
        self.password = None

    def close(self):
        if self.client is not None:
            self.client.close()
            self.client = None

    def connect(self):
        import paramiko
        if self.client is not None and self.client.get_transport().is_active():
            return
        self.close()
        config = self.config
        client = paramiko.SSHClient()
        client.load_host_keys(str(Path('~/.ssh/known_hosts').expanduser()))
        client.set_missing_host_key_policy(paramiko.RejectPolicy())
        self.client = client
        auth = {'look_for_keys': False, 'allow_agent': False}
        if config.get('credential_file'):
            if self.password is None:
                self.password = read_credential(config['credential_file'])
            auth['password'] = self.password
        else:
            auth.update(key_filename=str(Path(config['key_file']).expanduser()), allow_agent=True)
        client.connect(config['host'], port=config['port'], username=config['username'],
                       timeout=6, banner_timeout=6, auth_timeout=6, **auth)
        client.get_transport().set_keepalive(20)

    def poll(self):
        channel = None
        try:
            self.connect()
            channel = self.client.get_transport().open_session(timeout=10)
            channel.settimeout(10)
            channel.exec_command('python3 -')
            channel.sendall((HERE / 'remote_probe.py').read_bytes())
            channel.shutdown_write()
            output = bytearray()
            deadline = time.monotonic() + 22
            while True:
                if time.monotonic() > deadline:
                    raise TimeoutError()
                if channel.recv_ready():
                    output.extend(channel.recv(65536))
                if channel.recv_stderr_ready():
                    channel.recv_stderr(65536)  # Do not expose remote stderr.
                if len(output) > 1024 * 1024:
                    raise ValueError('Unexpected probe output')
                if channel.exit_status_ready() and not channel.recv_ready() and not channel.recv_stderr_ready():
                    break
                time.sleep(0.02)
            if channel.recv_exit_status() != 0:
                raise RuntimeError('Remote probe failed')
            data = json.loads(output)
            if not isinstance(data, dict) or not data.get('gpus'):
                raise ValueError('Incomplete probe')
            return {'ok': True, 'checked_at': now_text(), 'data': data}
        except Exception as error:
            self.close()
            return {'ok': False, 'checked_at': now_text(), 'error': error_message(error)}
        finally:
            if channel is not None:
                channel.close()


def gpu_state(gpu):
    if gpu.get('processes'):
        return 'busy'
    used, util = gpu.get('used_mib'), gpu.get('util_percent')
    if used is not None and used > 256 or util is not None and util > 2:
        return 'busy'
    if not gpu.get('processes_known') or used is None or util is None:
        return 'unknown'
    return 'candidate'


class IdleTracker:
    def __init__(self, interval):
        self.states = {}
        self.last = {}
        self.reset_reasons = {}
        self.stale_after = max(30, interval * 2)

    def update(self, server, result, now):
        if not result['ok']:
            if server in self.states:
                self.reset_reasons[server] = '连接中断'
            self.states.pop(server, None)
            self.last.pop(server, None)
            return
        previous = self.states.get(server, {})
        if now - self.last.get(server, now) > self.stale_after:
            previous = {}
            self.reset_reasons[server] = '采样间隔过长'
        result.pop('idle_reset_reason', None)
        reason = self.reset_reasons.pop(server, None)
        if reason:
            result['idle_reset_reason'] = reason
        current = {}
        for gpu in result['data']['gpus']:
            status = gpu_state(gpu)
            count, since = previous.get(gpu['uuid'], (0, now))
            if status == 'candidate':
                count += 1
                current[gpu['uuid']] = (count, since)
                status = 'idle' if count >= 3 else 'candidate'
            else:
                count, since = 0, now
            gpu.update(status=status, idle_samples=count, idle_seconds=round(now - since))
        self.states[server], self.last[server] = current, now


def render(configs, results, received, pending, interval, stale_after, colab=None):
    from rich.console import Group
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

    blocks = [Text('GPU 实时监控  |  ' + now_text() + ' 北京时间', style='bold cyan'),
              Text(f'刷新 {interval:g} 秒 · Ctrl+C 退出 · 服务器只读观察')]
    if colab is not None:
        state = colab.snapshot()
        retry = state.get('retry_in')
        detail = state.get('detail', '')
        if retry is not None:
            detail += f' 下次尝试：{retry // 60:02d}:{retry % 60:02d}'
        blocks.append(Panel(Group(
            Text(state['status'], style='bold cyan'),
            Text(f"尝试 {state['attempts']}/40 · " + state.get('checked_at', '')),
            Text(detail),
            Text('连接成功可能消耗计算单元；无公开库存查询，不能保证分配到 A100。', style='dim'),
        ), title='Google Colab · A100'))
    styles = {'busy': 'red', 'unknown': 'yellow', 'candidate': 'yellow', 'idle': 'green'}
    for key, config in enumerate(configs):
        result = results.get(key)
        title = f"{config['name']}  :{config['port']}"
        if result is None:
            blocks.append(Panel(Text('正在连接并读取 GPU 状态……'), title=title))
            continue
        if not result['ok']:
            blocks.append(Panel(Text(result['error'] + '\n没有当前有效数据，不能判断空闲。', style='red'), title=title))
            continue
        data = result['data']
        age = max(0, int(time.monotonic() - received[key]))
        stale = age > stale_after
        header = [Text(f"采集 {result['checked_at']}  · {age} 秒前" + (' · 正在刷新' if key in pending else ''))]
        if stale:
            header.append(Text('数据已过期，下表仅为上次结果，当前状态未知。', style='bold yellow'))
        if result.get('idle_reset_reason'):
            header.append(Text(result['idle_reset_reason'] + '；空闲观察已重新计时。', style='yellow'))
        memory = data.get('memory')
        if memory:
            limit = f"{memory['limit_gib']:.0f}" if memory['limit_gib'] is not None else '不限'
            header.append(Text(f"{memory['scope']}：{memory['used_gib']:.1f} / {limit} GiB"))
        table = Table(expand=True, padding=(0, 1), box=None, pad_edge=False)
        for name in ['GPU', '状态', '空闲时长', '已用/总量 GiB', '剩余 GiB', '利用率', 'PID / 任务']:
            table.add_column(name, no_wrap=True, overflow='ellipsis', ratio=2 if name == 'PID / 任务' else None)
        for gpu in data['gpus']:
            status = 'unknown' if stale else gpu['status']
            label = {'busy': '占用', 'unknown': '未知', 'candidate': f"空闲候选 {gpu['idle_samples']}/3",
                     'idle': '确认空闲'}[status]
            duration = '—'
            if status in ('candidate', 'idle'):
                seconds = gpu['idle_seconds'] + age
                duration = f'{seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}'
            def gib(field):
                value = gpu.get(field)
                return '?' if value is None else f'{value / 1024:.1f}'
            process = '；'.join(str(p['pid']) + ' ' + clean(p.get('task') or Path(p['name']).name)
                               for p in gpu['processes'])
            if not process:
                process = '无 GPU 进程' if gpu['processes_known'] else '进程信息不可用'
            table.add_row(str(gpu['index']), Text(label, style=styles[status]), duration,
                          gib('used_mib') + '/' + gib('total_mib'), gib('free_mib'),
                          '?' if gpu['util_percent'] is None else f"{gpu['util_percent']:.0f}%", Text(process))
        queues = data.get('queues', [])
        notes = [Text(clean(q), style='yellow') for q in queues]
        if not queues:
            notes = [Text('未发现已知队列脚本；仍可能有外部调度或他人启动任务。', style='dim')]
        blocks.append(Panel(Group(*header, table, *notes), title=title))
    blocks.append(Text('空闲需连续 3 次确认；队列仍可能重新占卡。缺失指标或断线显示未知。', style='dim'))
    return Group(*blocks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=HERE / 'servers.json')
    parser.add_argument('--interval', type=float, default=10)
    parser.add_argument('--once', action='store_true', help='Collect once, then exit')
    parser.add_argument('--cycles', type=int, default=0, help='Stop after N polls; 0 means continuous')
    parser.add_argument('--json', action='store_true', help='Print one JSON record per server per poll')
    parser.add_argument('--colab', action='store_true', help='Open Edge and retry Colab A100 connections')
    args = parser.parse_args()
    if args.colab and (args.json or args.once or args.cycles):
        parser.error('--colab requires continuous interactive mode')
    if args.interval < 1 or args.cycles < 0:
        parser.error('interval must be >=1 and cycles >=0')
    configs = json.loads(args.config.read_text(encoding='utf-8-sig'))
    if not configs:
        parser.error('Server config is empty')
    logger = logging.getLogger('paramiko')
    logger.addHandler(logging.NullHandler())
    logger.propagate = False
    servers = [Server(c) for c in configs]
    results, received = {}, {}
    tracker = IdleTracker(args.interval)
    limit = 1 if args.once else args.cycles
    from rich.console import Console
    from rich.live import Live
    console = Console()
    colab = None
    if args.colab:
        from colab_watch import ColabWatcher, launch_login_browser
        try:
            console.print('先在普通 Edge 完成 Google 登录；此阶段不由自动化控制。登录状态保存在监控专用配置中。')
            launch_login_browser()
            confirmation = console.input('登录完成后，关闭刚打开的全部监控专用 Edge 窗口，再输入 OK 继续（回车跳过）：').strip()
        except OSError:
            console.print('无法打开登录窗口，请检查 Microsoft Edge。')
            confirmation = ''
        except (KeyboardInterrupt, EOFError):
            return 0
        if confirmation.upper() == 'OK':
            colab = ColabWatcher()
            colab.start()
        try:
            if colab is not None:
                console.print('正在重新打开已登录的 Colab。请打开一个笔记本，选择 A100 并保存运行时设置。')
                console.print('每 3 分钟重试连接，最多 40 次；连接后可能消耗计算单元。Ctrl+C 退出。')
                while not colab.ready.wait(0.2):
                    pass
                if not colab.thread.is_alive():
                    console.print(colab.snapshot()['detail'])
                else:
                    confirmation = console.input('设置完成后输入 A100 开始（直接回车仅监控服务器）：').strip()
                    if confirmation.upper() == 'A100':
                        colab.armed.set()
                    else:
                        colab.close()
                        colab = None
        except (KeyboardInterrupt, EOFError):
            if colab is not None:
                colab.close()
            return 0
    live_context = nullcontext(None) if args.json or args.once else Live(console=console, refresh_per_second=2, vertical_overflow='visible')
    pool = ThreadPoolExecutor(max_workers=len(servers))
    try:
        with live_context as live:
            cycle = 0
            while not limit or cycle < limit:
                started = time.monotonic()
                futures = {pool.submit(server.poll): i for i, server in enumerate(servers)}
                while futures:
                    done, _ = wait(futures, timeout=0.2, return_when=FIRST_COMPLETED)
                    for future in done:
                        key = futures.pop(future)
                        result = future.result()
                        received[key] = time.monotonic()
                        tracker.update(key, result, received[key])
                        results[key] = result
                        if args.json:
                            print(json.dumps({'server': configs[key]['name'], 'port': configs[key]['port'],
                                              **result}, ensure_ascii=True), flush=True)
                    if live is not None:
                        live.update(render(configs, results, received, set(futures.values()), args.interval, tracker.stale_after, colab))
                cycle += 1
                if limit and cycle >= limit:
                    break
                while time.monotonic() - started < args.interval:
                    if live is not None:
                        live.update(render(configs, results, received, set(), args.interval, tracker.stale_after, colab))
                    time.sleep(0.2)
        if args.once and not args.json:
            console.print(render(configs, results, received, set(), args.interval, tracker.stale_after, colab))
    except KeyboardInterrupt:
        if not args.json:
            console.print('监控已停止。')
    finally:
        if colab is not None:
            colab.close()
        for server in servers:
            server.close()
        pool.shutdown(wait=True, cancel_futures=True)
        for server in servers:
            server.close()
    return 0 if all(r['ok'] for r in results.values()) and len(results) == len(servers) else 1


if __name__ == '__main__':
    raise SystemExit(main())
