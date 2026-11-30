"""One-shot CPU-only remote semantics probe; no remote deployment or retries."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from monitor.gpu_monitor import Server

REMOTE = r'''
import contextlib, io, json, os, socket, hashlib
from pathlib import Path
from collections import Counter
assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
root = Path('/root/data2/w2s_mvp')
assert root.is_dir() and Path(os.environ['TMPDIR']).resolve().is_relative_to(root)
manifest_path = root / 'data/alfworld/manifests_20261128_v1/alfworld_manifest.json'
manifest = json.loads(manifest_path.read_text())
partitions, stats = {}, {}
for key, part in manifest['partitions'].items():
    path = manifest_path.parent / part['file']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == part['sha256']
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    partitions[key] = rows
    stats[key] = {'count': len(rows), 'unique_scene_groups': len({r['scene_group'] for r in rows}),
        'by_task_type': {task: {'count': sum(r['task_type']==task for r in rows),
            'unique_scene_groups': len({r['scene_group'] for r in rows if r['task_type']==task})}
            for task in sorted({r['task_type'] for r in rows})}}
import textworld
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos
samples = []
for task in sorted(stats['train_smoke']['by_task_type']):
    row = next(r for r in partitions['train_smoke'] if r['task_type']==task)
    with contextlib.redirect_stdout(io.StringIO()):
        infos = textworld.EnvInfos(admissible_commands=True, won=True, lost=True, moves=True,
                                   extras=['goal', 'expert_plan'])
        env = textworld.start(row['game_file'], request_infos=infos, wrappers=[AlfredDemangler, AlfredInfos])
        if hasattr(env, 'seed'): env.seed(row['seed'])
        initial = env.reset()
        def public_check(state, done):
            return {'raw_done': bool(done), 'won': bool(state.get('won')),
                    'lost': bool(state.get('lost')), 'moves': state.get('moves')}
        before = initial.get('moves')
        state, _, done = env.step('do nonexistent xyzzy action')
        invalid = {**public_check(state, done), 'moves_before': before}
        looks = []
        for i in range(60):
            state, _, done = env.step('look')
            looks.append(public_check(state, done))
            if done: break
        state = env.reset()
        plan = state.get('extra.expert_plan') or state.get('expert_plan')
        if plan is None:
            plan = getattr(getattr(env, '_game_state', None), 'extra.expert_plan', None)
        expert = []
        if plan:
            for action in plan:
                state, _, done = env.step(action)
                expert.append(public_check(state, done))
                if done: break
        env.close()
    samples.append({'task_type': task, 'invalid': invalid, 'look_steps': len(looks),
        'look_terminal': any(s['raw_done'] for s in looks), 'look_last': looks[-1],
        'expert_plan_available': bool(plan), 'expert_steps': len(expert),
        'expert_terminal': expert[-1] if expert else None,
        'unexpected_failure_done': any(s['raw_done'] and (not s['won'] or s['lost']) for s in looks+expert+[invalid])})
ok = len(samples)==6 and all(not s['unexpected_failure_done'] and not s['invalid']['raw_done']
    and s['look_steps']==60 and not s['look_terminal'] and s['expert_terminal']
    and s['expert_terminal']['raw_done'] and s['expert_terminal']['won']
    and not s['expert_terminal']['lost'] for s in samples)
print('PROBE_JSON:' + json.dumps({'hostname': socket.gethostname(), 'project_root': str(root),
    'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'], 'manifest_sha256': hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
    'partitions': stats, 'samples': samples, 'public_success_contract_verified': ok,
    'scope': 'six smoke tasks; empirical validation, not proof over all failure states'}))
'''

def main():
    configs = json.loads(Path('monitor/servers.json').read_text(encoding='utf-8-sig'))
    config = next(c for c in configs if int(c['port']) == 34591)
    server = Server(config)
    result = {'port': 34591, 'attempts': 1}
    try:
        server.connect()
        command = ('cd /root/data2/w2s_mvp && CUDA_VISIBLE_DEVICES='' '
                   'PYTHONDONTWRITEBYTECODE=1 TMPDIR=/root/data2/w2s_mvp/tmp '
                   '/root/data2/w2s_mvp/.venv-agentic/bin/python -')
        stdin, stdout, stderr = server.client.exec_command(command, timeout=240)
        stdin.write(REMOTE)
        stdin.channel.shutdown_write()
        out, err = stdout.read().decode(), stderr.read().decode()
        code = stdout.channel.recv_exit_status()
        result.update(exit_code=code)
        if code:
            result.update(error=err[-4000:])
        else:
            line = next(line for line in out.splitlines() if line.startswith('PROBE_JSON:'))
            result.update(json.loads(line.removeprefix('PROBE_JSON:')))
    except Exception as error:
        result.update(error_type=type(error).__name__)
    finally:
        server.close()
    target = Path('runs/agentic_v2_20261129/remote_raw_done_probe.json')
    target.write_text(json.dumps(result, indent=2, ensure_ascii=False)+'\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=True))
    return 0 if result.get('public_success_contract_verified') else 1

if __name__ == '__main__':
    raise SystemExit(main())
