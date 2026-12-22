"""One bounded GPU request round via the official CLI. No training or session teardown."""
import argparse
from dataclasses import replace
from datetime import datetime
import json
import os
from pathlib import Path
import re
import sys
from time import monotonic, sleep
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from colab_hub import colab_cli as cli, local_config
from colab_hub.ledger import Ledger, _lock
from colab_hub.models import Account, from_jsonable, validate_id


SMI = '''import subprocess
print(subprocess.check_output(['nvidia-smi', '--query-gpu=name,memory.total,memory.free,utilization.gpu',
                               '--format=csv,noheader,nounits'], text=True).strip())'''


def verify(account, name, rows, log):
    if len(rows) != 1 or rows[0]['orphan'] or rows[0]['name'] != name or rows[0]['variant'] != 'GPU':
        log('other_session_present', count=len(rows))
        return 2
    log('verifying', session=name)
    try:
        output = cli._run('exec', '-s', name, '--timeout', '45', account=account, code=SMI, timeout=65)
        gpu = re.search(r'(?m)^([a-zA-Z0-9 ._-]+),\s*(\d+),\s*(\d+),\s*(\d+)\s*$', output)
        if not gpu:
            log('nvidia-smi_unconfirmed')
            return 2
        model, total, free, util = gpu.groups()
        log('nvidia-smi', model=model, total_mib=int(total), free_mib=int(free), utilization_pct=int(util))
    finally:
        info = cli.usage(account=account)
        log('colab usage', **info)
    if not re.search(r'\b(H100|A100|G4|L4|RTX PRO 6000)\b', model, re.I):
        log('unexpected_card_check_billing')
        return 2
    log('verified', session=name, gpu=model)
    return 0


def acquire(account, routes, a100, log):
    name = validate_id('hub_' + account.alias, 'session')
    shapes = {'both': [False, True], 'standard': [False], 'high': [True]}[a100]
    plan = [('H100', False), *(('A100', hm) for hm in shapes), ('G4', False), ('L4', False)]
    for i, (gpu, hm) in enumerate(plan):
        node = routes[i % len(routes)]
        target = replace(account, proxy_url=f'http://127.0.0.1:{node}') if node else account
        # The previous post-request reconciliation also serves as the next preflight.
        if i == 0 or node != routes[(i-1) % len(routes)]:
            rows = cli.sessions(account=target)
            if rows:
                return verify(target, name, rows, log)
            info = cli.usage(account=target)
            log('preflight', **info)
            if info['active_assignments'] or info['balance_cu'] <= 0:
                log('check_account')
                return 2
        log('request', gpu=gpu, high_mem=hm, route=node or 'profile', attempt=i+1, limit=len(plan))
        start = monotonic()
        # cli.provision sets COLAB_CLI_ASSIGN_RETRIES=0 in the child process.
        try:
            result = cli.provision(name, gpu=gpu, high_mem=hm, account=target)
        except cli.ColabError as exc:
            result = dict(ok=False, error_code=exc.error_code)
        status = result.get('http_status')
        log('result', gpu=gpu, seconds=round(monotonic()-start, 1),
            result='READY' if result['ok'] else status or result.get('error_code'))
        rows = cli.sessions(account=target)
        if not rows and (result['ok'] or result.get('error_code') in ('allocation_unconfirmed', 'colab_timeout')):
            sleep(3)
            rows = cli.sessions(account=target)
        if rows:
            return verify(target, name, rows, log)
        if result['ok'] or status not in (502, 503, 504):
            log('stopped_check_session')
            return 2
    log('exhausted', **cli.usage(account=target))
    return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--alias', required=True)
    parser.add_argument('--a100', choices=['both', 'standard', 'high'], default='both')
    parser.add_argument('--proxy-port', type=int, action='append', help='trusted local HTTP proxy, repeat to rotate')
    args = parser.parse_args()
    if any(not 1 <= p <= 65535 for p in args.proxy_port or []):
        parser.error('invalid proxy port')
    cfg = SimpleNamespace(root=os.getenv('COLAB_HUB_ROOT', local_config.default_root()), command='status',
                          hf_repo_id=os.getenv('HF_REPO_ID'), hf_repo_type=os.getenv('HF_REPO_TYPE'))
    local_config.resolve(cfg)
    store = SimpleNamespace(repo_id=cfg.hf_repo_id, repo_type=cfg.hf_repo_type, branch='main') if cfg.hf_repo_id else None
    ledger = Ledger(cfg.root, store)

    def log(event, **fields):
        line = json.dumps(dict(at=datetime.now().astimezone().isoformat(timespec='seconds'), event=event, **fields))
        print(line, flush=True)
        with (cfg.root/'gpu-once.jsonl').open('a', encoding='utf8') as f:
            f.write(line+'\n')

    try:
        alias = validate_id(args.alias)
        with _lock(cfg.root/f'allocation-{alias}.state', timeout=0):
            account = from_jsonable(Account, json.loads(ledger.path.read_bytes())['accounts'][alias])
            if account.status != 'active' or account.alias != alias:
                raise ValueError
            return acquire(account, args.proxy_port or [None], args.a100, log)
    except TimeoutError:
        log('allocation_busy')
    except cli.ColabError as exc:
        log('stopped', error=exc.error_code)
    except (KeyError, OSError, TypeError, ValueError):
        log('check_local_profile')
    except KeyboardInterrupt:
        log('interrupted_check_session')
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
