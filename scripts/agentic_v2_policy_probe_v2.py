"""Authorized supplementary smoke-only CPU success contract probe."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from monitor.gpu_monitor import Server

REMOTE = r'''
import contextlib, hashlib, inspect, io, json, os, socket
from pathlib import Path
import textworld
from alfworld.agents.environment.alfred_tw_env import AlfredDemangler, AlfredInfos
from textworld.envs.pddl.pddl import PddlEnv
assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
root = Path('/root/data2/w2s_mvp')
manifest_path = root / 'data/alfworld/manifests_20261128_v1/alfworld_manifest.json'
manifest = json.loads(manifest_path.read_text())
entry = manifest['partitions']['train_smoke']
path = manifest_path.parent / entry['file']
assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256']
rows = [json.loads(s) for s in path.read_text().splitlines() if s.strip()]
samples=[]
for kind in sorted({r['task_type'] for r in rows}):
    row = next(r for r in rows if r['task_type']==kind)
    with contextlib.redirect_stdout(io.StringIO()):
        env = textworld.start(row['game_file'], request_infos=textworld.EnvInfos(
            admissible_commands=True, won=True, lost=True, moves=True, policy_commands=True),
            wrappers=[AlfredDemangler, AlfredInfos])
        env.seed(row['seed'])
        state=env.reset()
        plan=list(state.get('policy_commands') or [])
        env.request_infos.policy_commands=False
        assert 0<len(plan)<=50, 'Smoke expert plan must fit L=50'
        trajectory=[]
        actions=['look']*(50-len(plan))+plan
        for index, action in enumerate(actions, 1):
            state, _, done=env.step(action)
            trajectory.append({'action_call':index,'raw_done':bool(done), 'won':bool(state.get('won')),
                'lost':bool(state.get('lost')), 'moves':state.get('moves')})
            if done: break
        env.close()
    samples.append({'task_type':kind, 'expert_steps':len(plan), 'padding_look_steps':50-len(plan),
        'steps':trajectory, 'success_at_L50':len(trajectory)==50 and trajectory[-1]['raw_done']
        and trajectory[-1]['won'] and not trajectory[-1]['lost'],
        'raw_done_equivalence':all(s['raw_done']==(s['won'] and not s['lost']) for s in trajectory)})
    print('SAMPLE_JSON:'+json.dumps(samples[-1]),flush=True)
sources={name:inspect.getsource(obj) for name,obj in [('PddlEnv.step',PddlEnv.step),
    ('PddlEnv',PddlEnv),('AlfredInfos',AlfredInfos)]}
ok=len(samples)==6 and all(s['success_at_L50'] and s['raw_done_equivalence'] for s in samples)
print('PROBE_JSON:'+json.dumps({'port':34591,'hostname':socket.gethostname(), 'project_root':str(root),
    'cuda_visible_devices':os.environ['CUDA_VISIBLE_DEVICES'], 'partition_accessed':['train_smoke'],
    'samples':samples,'public_success_contract_verified':ok, 'frozen_sources':sources,
    'source_sha256':{k:hashlib.sha256(v.encode()).hexdigest() for k,v in sources.items()},
    'scope':'six smoke success trajectories padded to action call 50; first probe separately verifies invalid/no time limit'}))
'''

def main():
    target=Path('runs/agentic_v2_20261129/remote_raw_done_policy_probe_v2.json')
    if target.exists():
        raise FileExistsError('Supplementary probe never overwrites/retries an existing result')
    configs=json.loads(Path('monitor/servers.json').read_text(encoding='utf-8-sig'))
    server=Server(next(c for c in configs if int(c['port'])==34591))
    result={'attempts':1}
    try:
        server.connect()
        i,o,e=server.client.exec_command("cd /root/data2/w2s_mvp && CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 TMPDIR=/root/data2/w2s_mvp/tmp /root/data2/w2s_mvp/.venv-agentic/bin/python -",timeout=1800)
        i.write(REMOTE)
        i.channel.shutdown_write()
        lines=[]
        result['samples']=[]
        for line in o:
            lines.append(line)
            if line.startswith('SAMPLE_JSON:'):
                result['samples'].append(json.loads(line[12:]))
                target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
                print('Completed smoke type: '+result['samples'][-1]['task_type'],flush=True)
        out,err=''.join(lines),e.read().decode()
        result['exit_code']=o.channel.recv_exit_status()
        if result['exit_code']:
            result['error']=err[-4000:]
        else:
            result.update(json.loads(next(s for s in out.splitlines() if s.startswith('PROBE_JSON:'))[11:]))
    except Exception as error:
        result['error_type']=type(error).__name__
    finally:
        server.close()
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({k:v for k,v in result.items() if k not in ('samples','frozen_sources')},ensure_ascii=True))
    return 0 if result.get('public_success_contract_verified') else 1

if __name__=='__main__':
    raise SystemExit(main())
