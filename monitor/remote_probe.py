"""Read-only Linux probe. Sent over SSH stdin; no remote installation needed."""
import datetime
import json
import pathlib
import re
import socket
import subprocess
import xml.etree.ElementTree as ET


def number(value):
    match = re.fullmatch(r'([0-9]+(?:\.[0-9]+)?)(?:\s+.*)?', (value or '').strip())
    return float(match[1]) if match else None


def parse_gpus(xml, indices):
    visible = {uuid.strip(): int(index) for index, uuid in
               (line.split(',', 1) for line in indices.splitlines() if line.strip())}
    result = []
    for gpu in ET.fromstring(xml).findall('gpu'):
        processes = gpu.find('processes')
        known = processes is not None and not (processes.text or '').strip()
        result.append({
            # minor_number can differ from nvidia-smi / CUDA's visible index.
            'index': visible[gpu.findtext('uuid')], 'uuid': gpu.findtext('uuid'),
            'name': gpu.findtext('product_name'),
            'used_mib': number(gpu.findtext('fb_memory_usage/used')),
            'free_mib': number(gpu.findtext('fb_memory_usage/free')),
            'total_mib': number(gpu.findtext('fb_memory_usage/total')),
            'util_percent': number(gpu.findtext('utilization/gpu_util')),
            'processes_known': known,
            'processes': [{'pid': int(p.findtext('pid')),
                           'name': p.findtext('process_name') or 'unknown',
                           'used_mib': number(p.findtext('used_memory'))}
                          for p in gpu.findall('processes/process_info')],
        })
    if not result:
        raise ValueError('No GPUs reported')
    return sorted(result, key=lambda g: g['index'])


def rl_task_label(args):
    """Read only the RL output status; never expose argv or verifier contents."""
    def option(name):
        return args[args.index(name) + 1] if name in args else None
    label = 'W2S RL'
    try:
        method = option('--method')
        label = 'W2S ' + method if method in ('grpo', 'random', 'entropy', 'utility') else 'W2S RL'
        output, budget = option('--output'), int(option('--total-tokens'))
        if budget <= 0 or not output or not pathlib.Path(output).is_absolute():
            return label
        state = json.loads((pathlib.Path(output) / 'status.json').read_text(encoding='utf-8'))
        tokens = state['rollout_tokens']
        if type(tokens) is not int or not 0 <= tokens <= budget:
            return label
        progress = str(tokens) + '/' + str(budget)
        status, phase = state.get('status'), state.get('phase')
        if status == 'completed':
            stage = '已完成'
        elif status == 'failed':
            stage = '失败'
        elif status == 'loading':
            stage = '加载'
        elif phase in ('development_evaluation', 'final_sealed_test'):
            done, total = state.get('evaluation_processed'), state.get('evaluation_target')
            if type(done) is int and type(total) is int and 0 <= done <= total and total > 0:
                progress = str(done) + '/' + str(total)
            stage = ''
        else:
            stage = ''
        return label + ' ' + (stage + ' ' if stage else '') + progress
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return label


def rl_queue_label(args):
    """Show full progress below the GPU table without exposing job commands."""
    try:
        plan = json.loads(pathlib.Path(args[args.index('--plan') + 1]).read_text(encoding='utf-8'))
        lane = int(args[args.index('--lane') + 1])
        state = json.loads((pathlib.Path(plan['run_dir']) / ('lane' + str(lane)) / 'state.json').read_text(encoding='utf-8'))
        jobs = [job for job in plan['jobs'] if job['lane'] == lane]
        current = state['jobs'][-1]
        index = next(i for i, job in enumerate(jobs) if job['control'] == current['control'])
        status = {'running': '运行', 'starting': '启动', 'completed': '完成', 'failed': '失败',
                  'waiting_dependency': '等待依赖', 'waiting_idle': '等待空卡',
                  'stopped': '停止', 'stopped_by_dependency': '依赖阻断', 'inconclusive': '未完成验收'}.get(state.get('status'), '未知')
        following = rl_task_label(jobs[index + 1]['argv']) if index + 1 < len(jobs) else '无'
        return ('W2S 队列' + str(lane) + '（' + status + '）：' + rl_task_label(jobs[index]['argv']) +
                '；下一：' + following)
    except (OSError, ValueError, TypeError, KeyError, IndexError, StopIteration):
        return ''


def _agentic_option(args, name):
    values = []
    for i, arg in enumerate(args):
        if arg == name:
            if i + 1 >= len(args) or not args[i + 1] or args[i + 1].startswith('--'):
                raise ValueError('Missing option')
            values.append(args[i + 1])
        elif arg.startswith(name + '='):
            values.append(arg[len(name) + 1:])
    if len(values) != 1 or not values[0]:
        raise ValueError('Ambiguous option')
    return values[0]


def agentic_task_label(args):
    """Expose only the stage and validated counters, never errors or task contents."""
    label = 'W2S agentic'
    stages = ('preflight', 'dev_calibrate', 'seen_lock', 'sealed_test')
    try:
        stage = _agentic_option(args, '--stage')
        if stage not in stages:
            return label
        label += ':' + stage
        output = pathlib.Path(_agentic_option(args, '--output'))
        if not output.is_absolute():
            return label
        state = json.loads((output / 'status.json').read_text(encoding='utf-8'))
        if not isinstance(state, dict) or state.get('stage') != stage:
            return label
        done, total = state.get('processed_episodes'), state.get('target_episodes')
        if type(done) is not int or type(total) is not int or not 0 <= done <= total or total <= 0:
            return label
        status = {'loading': '加载', 'running': '', 'completed': '已完成', 'failed': '失败'}.get(state.get('status'))
        if status is None:
            return label
        return label + ' ' + (status + ' ' if status else '') + str(done) + '/' + str(total)
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return label


def agentic_queue_label(args):
    """Read the supervisor state without revealing argv, paths or exception details."""
    try:
        path = pathlib.Path(_agentic_option(args, '--plan'))
        if not path.is_absolute():
            return ''
        plan = json.loads(path.read_text(encoding='utf-8'))
        directory = pathlib.Path(plan['state_dir'])
        if not directory.is_absolute():
            return ''
        state = json.loads((directory / 'state.json').read_text(encoding='utf-8'))
        jobs = state['jobs']
        if not isinstance(jobs, list) or any(not isinstance(job, dict) for job in jobs):
            return ''
        done = sum(job.get('status') == 'completed' for job in jobs)
        statuses = {'waiting': '等待空卡', 'waiting_idle': '等待空卡', 'starting': '启动',
                    'running': '运行', 'completed': '完成', 'failed': '失败', 'stopped': '停止',
                    'stopping_after_job': '当前任务结束后停止', 'stopped_by_gate': '门控阻断',
                    'claimed_on_peer': '另一台机器已认领，未启动'}
        status = statuses.get(state.get('status'), '未知')
        active = state.get('active_job')
        if active is None:
            active = '无'
        elif (not isinstance(active, str) or not re.fullmatch(r'[A-Za-z0-9_-]{1,100}', active)
              or not any(job.get('name') == active for job in jobs)):
            active = '未知'
        tag = plan.get('lane_tag')
        suffix = '[' + tag + ']' if isinstance(tag, str) and re.fullmatch(r'[A-Za-z0-9_-]{1,32}', tag) else ''
        return ('W2S Agentic队列' + suffix + '（' + status + '）：已完成 ' + str(done) + '/' + str(len(jobs)) +
                '；当前：' + active)
    except (OSError, ValueError, TypeError, KeyError, IndexError):
        return ''


def task_label(pid):
    """Only return whitelisted task labels, never full argv or environment."""
    for _ in range(8):
        try:
            proc = pathlib.Path('/proc') / str(pid)
            args = (proc / 'cmdline').read_bytes().decode(errors='replace').split('\0')
            if re.fullmatch(r'W2S:(?:grpo|random|entropy|utility|rl) [A-Za-z0-9: /().%=_-]{1,90}', args[0]):
                return args[0]
            options = dict(a.split('=', 1) for a in args if '=' in a)
            if 'w2s.agentic.mve_runner' in args:
                return agentic_task_label(args)
            if 'w2s.hard_math_rl' in args:
                return rl_task_label(args)
            if 'w2s.train' in args and '--method' in args:
                return 'W2S 实验 ' + args[args.index('--method') + 1]
            if 'w2s.collect_labels' in args:
                return 'W2S 节点价值标签采集'
            if 'trainer.default_local_dir' in options:
                label = pathlib.Path(options['trainer.default_local_dir']).parent.name
                total = options.get('trainer.total_training_steps')
                log = options.get('trainer.output_log_path')
                if log:
                    with open(log, 'rb') as f:
                        f.seek(0, 2)
                        f.seek(max(0, f.tell() - 65536))
                        steps = re.findall(rb' - Step (\d+):', f.read())
                    if steps:
                        label += ' ' + steps[-1].decode() + '/' + (total or '?')
                return '训练 ' + label
            if any(a.endswith('run_eval.py') or a == 'loopopd_experiments.evaluate' for a in args):
                flag = '--model' if '--model' in args else '--model_path'
                if flag in args:
                    return '评测 ' + pathlib.Path(args[args.index(flag) + 1]).name
                return '评测'
            if 'loopopd_experiments/train.py' in ' '.join(args) and '--method' in args:
                return '训练 ' + args[args.index('--method') + 1]
            pid = int(next(l.split()[1] for l in (proc / 'status').read_text().splitlines()
                           if l.startswith('PPid:')))
            if pid <= 1:
                break
        except (OSError, ValueError, IndexError, StopIteration):
            break
    return ''


def queue_notes():
    notes = []
    for proc in pathlib.Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            args = (proc / 'cmdline').read_bytes().decode(errors='replace').split('\0')
            if any(arg in ('agentic_mve_queue', 'scripts.agentic_mve_queue')
                   or pathlib.Path(arg).name == 'agentic_mve_queue.py' for arg in args):
                label = agentic_queue_label(args)
                if label:
                    notes.append(label)
            if any(pathlib.Path(arg).name == 'rl_batch_supervisor.py' for arg in args):
                label = rl_queue_label(args)
                if label:
                    notes.append(label)
            if any(name in args for name in ['w2s.gpu_queue', 'w2s.parallel_batch']) and '--state-dir' in args:
                directory = pathlib.Path(args[args.index('--state-dir') + 1])
                state = json.loads((directory / 'state.json').read_text())
                done = sum(j.get('status') == 'completed' for j in state['jobs'])
                mode = '；四卡并行批次' if 'w2s.parallel_batch' in args else '；门槛连续空闲 >10 分钟'
                notes.append('W2S 任务：' + str(state['status']) + '；完成 ' + str(done) + '/' +
                             str(len(state['jobs'])) + mode)
            for arg in args:
                if pathlib.Path(arg).name == 'run_training50.py':
                    state = json.loads((pathlib.Path(arg).parent / 'pipeline_state.json').read_text())
                    pending = sum(j.get('status') not in ('completed', 'skipped', 'running')
                                  for j in state.get('jobs', []))
                    notes.append('自动队列：' + str(state.get('active_job', '?')) +
                                 '；待办 ' + str(pending) + ' 项，可能重新占用两卡')
                elif pathlib.Path(arg).name in ('run_opd_one_2gpu.sh', 'run_opd_merge_2gpu.sh'):
                    i = args.index(arg)
                    notes.append('任务脚本：' + ' '.join(args[i + 1:i + 4]))
        except (OSError, ValueError, TypeError):
            continue
    return sorted(set(notes))


def memory_info():
    root = pathlib.Path('/sys/fs/cgroup')
    try:
        maximum = (root / 'memory.max').read_text().strip()
        return {'used_gib': int((root / 'memory.current').read_text()) / 2**30,
                'limit_gib': None if maximum == 'max' else int(maximum) / 2**30,
                'scope': '容器 RAM（含缓存）'}
    except OSError:
        return None


def main():
    xml = subprocess.check_output(['nvidia-smi', '-q', '-x'], text=True, timeout=8)
    indices = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid',
                                       '--format=csv,noheader'], text=True, timeout=8)
    gpus = parse_gpus(xml, indices)
    labels = {}
    for gpu in gpus:
        for process in gpu['processes']:
            pid = process['pid']
            if pid not in labels:
                labels[pid] = task_label(pid)
            process['task'] = labels[pid]
    print(json.dumps({'hostname': socket.gethostname(),
                      'sampled_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                      'gpus': gpus, 'memory': memory_info(), 'queues': queue_notes()},
                     ensure_ascii=True))


if __name__ == '__main__':
    main()
