import copy
import json
import subprocess
from types import SimpleNamespace

import pytest

from monitor.gpu_monitor import IdleTracker, Server, error_message, gpu_state, read_credential, render
from monitor.remote_probe import parse_gpus, rl_queue_label, rl_task_label, task_label


def idle_gpu(**updates):
    gpu = dict(uuid='GPU-test', index=0, used_mib=0, util_percent=0,
               processes=[], processes_known=True)
    gpu.update(updates)
    return gpu


@pytest.mark.parametrize('gpu,expected', [
    (idle_gpu(), 'candidate'),
    (idle_gpu(processes=[{'pid': 42}]), 'busy'),
    (idle_gpu(used_mib=12000, util_percent=0), 'busy'),
    (idle_gpu(used_mib=0, util_percent=100), 'busy'),
    (idle_gpu(processes_known=False), 'unknown'),
    (idle_gpu(used_mib=None), 'unknown'),
    (idle_gpu(util_percent=None), 'unknown'),
])
def test_idle_requires_complete_metrics_and_no_processes(gpu, expected):
    assert gpu_state(gpu) == expected


def test_three_observations_then_disconnect_resets_idle():
    tracker = IdleTracker(10)
    result = {'ok': True, 'data': {'gpus': [idle_gpu()]}}
    for t, status in [(0, 'candidate'), (10, 'candidate'), (20, 'idle')]:
        tracker.update(0, result, t)
        assert result['data']['gpus'][0]['status'] == status
    assert result['data']['gpus'][0]['idle_seconds'] == 20
    tracker.update(0, {'ok': False}, 30)
    tracker.update(0, result, 40)
    assert result['data']['gpus'][0]['idle_samples'] == 1


def test_stale_gap_and_new_process_reset_idle():
    tracker = IdleTracker(10)
    result = {'ok': True, 'data': {'gpus': [idle_gpu()]}}
    for t in [0, 10, 20]:
        tracker.update(0, result, t)
    tracker.update(0, result, 60)
    assert result['data']['gpus'][0]['idle_samples'] == 1
    busy = copy.deepcopy(result)
    busy['data']['gpus'][0]['processes'] = [{'pid': 42}]
    tracker.update(0, busy, 70)
    tracker.update(0, result, 80)
    assert result['data']['gpus'][0]['idle_samples'] == 1


def test_servers_and_gpu_uuids_have_independent_idle_counters():
    tracker = IdleTracker(10)
    first = {'ok': True, 'data': {'gpus': [idle_gpu()]}}
    for t in [0, 10, 20]:
        tracker.update(0, first, t)
    other = copy.deepcopy(first)
    tracker.update(1, other, 20)
    assert other['data']['gpus'][0]['idle_samples'] == 1
    first['data']['gpus'][0]['uuid'] = 'GPU-replacement'
    tracker.update(0, first, 30)
    assert first['data']['gpus'][0]['idle_samples'] == 1


def monitor_text(result, now, received, monkeypatch):
    Console = pytest.importorskip('rich.console').Console
    from monitor import gpu_monitor
    monkeypatch.setattr(gpu_monitor.time, 'monotonic', lambda: now)
    console = Console(width=200)
    with console.capture() as capture:
        console.print(render([dict(name='test', port=34591)], {0: result},
                             {0: received}, set(), 10, 30))
    return capture.get()


def test_idle_clock_visible_during_candidate_confirmation_and_without_jobs(monkeypatch):
    tracker = IdleTracker(10)
    for now in range(0, 631, 10):
        # Fresh probe results have no queued experiments; reaching either threshold must not reset time.
        result = dict(ok=True, checked_at='test', data=dict(gpus=[idle_gpu()], queues=[]))
        tracker.update(0, result, now)
        gpu = result['data']['gpus'][0]
        assert gpu['idle_seconds'] == now
        assert gpu['status'] == ('candidate' if now < 20 else 'idle')
        text = monitor_text(result, now, now, monkeypatch)
        assert '空闲时长' in text
        assert f'{now // 3600:02d}:{now // 60 % 60:02d}:{now % 60:02d}' in text


def test_idle_clock_advances_between_successful_polls_but_stops_when_stale(monkeypatch):
    tracker = IdleTracker(10)
    result = dict(ok=True, checked_at='test', data=dict(gpus=[idle_gpu()], queues=[]))
    for now in (0, 10, 20):
        tracker.update(0, result, now)
    assert '00:00:25' in monitor_text(result, 25, 20, monkeypatch)
    stale = monitor_text(result, 51, 20, monkeypatch)
    assert '未知' in stale
    assert '00:00:51' not in stale
    assert result['data']['gpus'][0]['idle_seconds'] == 20


@pytest.mark.parametrize('interruption,reason', [('gap', '采样间隔过长'), ('disconnect', '连接中断')])
def test_actual_idle_clock_reset_explains_interruption(monkeypatch, interruption, reason):
    tracker = IdleTracker(10)
    result = dict(ok=True, checked_at='test', data=dict(gpus=[idle_gpu()], queues=[]))
    for now in (0, 10, 20):
        tracker.update(0, result, now)
    if interruption == 'disconnect':
        tracker.update(0, dict(ok=False), 30)
    tracker.update(0, result, 60)
    assert result['data']['gpus'][0]['idle_seconds'] == 0
    text = monitor_text(result, 60, 60, monkeypatch)
    assert reason in text
    assert '重新计时' in text


def test_new_process_ends_displayed_idle_clock(monkeypatch):
    tracker = IdleTracker(10)
    result = dict(ok=True, checked_at='test', data=dict(gpus=[idle_gpu()], queues=[]))
    for now in (0, 10, 20):
        tracker.update(0, result, now)
    result['data']['gpus'][0]['processes'] = [dict(pid=42, name='python')]
    tracker.update(0, result, 30)
    text = monitor_text(result, 30, 30, monkeypatch)
    assert '占用' in text
    assert '00:00:30' not in text


def test_gpu_index_uses_uuid_mapping_not_minor_number():
    xml = '''<nvidia_smi_log><gpu><uuid>GPU-a</uuid><minor_number>2</minor_number>
      <fb_memory_usage><used>0 MiB</used><free>81153 MiB</free><total>81920 MiB</total></fb_memory_usage>
      <utilization><gpu_util>0 %</gpu_util></utilization><processes />
    </gpu></nvidia_smi_log>'''
    gpu = parse_gpus(xml, '0, GPU-a\n')[0]
    assert gpu['index'] == 0
    assert gpu['free_mib'] == 81153
    assert gpu_state(gpu) == 'candidate'
    assert gpu_state(parse_gpus(xml.replace('<processes />', ''), '0, GPU-a')[0]) == 'unknown'
    assert gpu_state(parse_gpus(xml.replace('<processes />', '<processes>N/A</processes>'), '0, GPU-a')[0]) == 'unknown'


def test_nvidia_unknown_values_are_not_zero():
    xml = '''<nvidia_smi_log><gpu><uuid>GPU-a</uuid><fb_memory_usage><used>N/A</used></fb_memory_usage>
      <utilization><gpu_util>N/A</gpu_util></utilization><processes />
    </gpu></nvidia_smi_log>'''
    assert gpu_state(parse_gpus(xml, '0, GPU-a')[0]) == 'unknown'


def test_error_output_never_copies_exception_details():
    for error in [OSError('secret-value'), RuntimeError('secret-value'), TimeoutError('secret-value')]:
        assert 'secret-value' not in error_message(error)
    server = Server({})
    def fail():
        raise OSError('secret-value')
    server.connect = fail
    result = server.poll()
    assert not result['ok']
    assert 'secret-value' not in str(result)


@pytest.mark.parametrize('phase,tokens,expected', [
    ('development_evaluation', 0, '16/256'),
    ('development_evaluation', 262144, '16/256'),
    ('development_evaluation', 524288, '16/256'),
    ('final_sealed_test', 524288, '16/256'),
    ('training', 262144, '262144/524288'),
    ('unknown-secret', 262144, '262144/524288'),
])
def test_rl_progress_labels(tmp_path, phase, tokens, expected):
    (tmp_path/'status.json').write_text(json.dumps(dict(status='running', phase=phase,
        rollout_tokens=tokens, updates=3, evaluation_processed=16, evaluation_target=256,
        answer='secret-answer')), encoding='utf-8')
    args = ['python', '-m', 'w2s.hard_math_rl', '--method', 'utility',
            '--output', str(tmp_path), '--total-tokens', '524288', '--secret', 'secret-value']
    assert rl_task_label(args) == 'W2S utility ' + expected


@pytest.mark.parametrize('status,expected', [('loading', '加载'), ('failed', '失败'), ('completed', '已完成')])
def test_rl_terminal_and_loading_labels(tmp_path, status, expected):
    (tmp_path/'status.json').write_text(json.dumps(dict(status=status, rollout_tokens=8,
        error='secret-error')), encoding='utf-8')
    assert rl_task_label(['--method', 'grpo', '--output', str(tmp_path), '--total-tokens', '8']) == (
        'W2S grpo ' + expected + ' 8/8')


@pytest.mark.parametrize('contents', [None, '{', '[]', '{}', '{"rollout_tokens": true}',
                                      '{"rollout_tokens": 999}', '{"rollout_tokens": "4"}'])
def test_rl_invalid_status_falls_back_without_exposing_details(tmp_path, contents):
    if contents is not None:
        (tmp_path/'status.json').write_text(contents, encoding='utf-8')
    assert rl_task_label(['--method', 'entropy', '--output', str(tmp_path), '--total-tokens', '8']) == 'W2S entropy'


@pytest.mark.parametrize('args,expected', [
    (['--method', 'random'], 'W2S random'),
    (['--method', 'random', '--output'], 'W2S random'),
    (['--method', 'secret-method'], 'W2S RL'),
    (['--method'], 'W2S RL'),
    (['--method', 'utility', '--output', 'relative', '--total-tokens', '8'], 'W2S utility'),
    (['--method', 'utility', '--output', 'relative', '--total-tokens', 'bad'], 'W2S utility'),
])
def test_rl_missing_options_fall_back(args, expected):
    assert rl_task_label(args) == expected


def test_rl_task_label_recognizes_only_expected_module(tmp_path, monkeypatch):
    from monitor import remote_probe
    proc = tmp_path/'123'
    proc.mkdir()
    (proc/'cmdline').write_bytes(b'python\0-m\0w2s.hard_math_rl\0--method\0random\0')
    original_path = remote_probe.pathlib.Path
    monkeypatch.setattr(remote_probe.pathlib, 'Path', lambda value: tmp_path if value == '/proc' else original_path(value))
    assert task_label(123) == 'W2S random'
    (proc/'cmdline').write_bytes(b'python\0-m\0other.module\0--method\0secret-value\0')
    assert task_label(123) == ''


def test_rl_queue_full_label_and_next_task(tmp_path):
    lane = tmp_path/'lane0'
    lane.mkdir()
    output = tmp_path/'grpo'
    output.mkdir()
    (output/'status.json').write_text(json.dumps(dict(status='running', phase='development_evaluation',
        rollout_tokens=0, evaluation_processed=16, evaluation_target=256)), encoding='utf-8')
    plan = dict(run_dir=str(tmp_path), jobs=[dict(lane=0, control='first', argv=[
        '--method', 'grpo', '--output', str(output), '--total-tokens', '524288']),
        dict(lane=0, control='next', argv=['--method', 'entropy'])])
    path = tmp_path/'plan.json'
    path.write_text(json.dumps(plan), encoding='utf-8')
    (lane/'state.json').write_text(json.dumps(dict(status='running', jobs=[dict(control='first')])), encoding='utf-8')
    args = ['python', 'rl_batch_supervisor.py', '--plan', str(path), '--lane', '0']
    assert rl_queue_label(args) == ('W2S 队列0（运行）：W2S grpo 16/256；下一：W2S entropy')
    (lane/'state.json').write_text('{', encoding='utf-8')
    assert rl_queue_label(args) == ''


def test_native_progress_title_remains_readable_after_argv_changes(tmp_path,monkeypatch):
    from monitor import remote_probe
    proc=tmp_path/'123'
    proc.mkdir()
    title='W2S:utility 123000/524288'
    (proc/'cmdline').write_bytes((title+'\0').encode())
    original_path=remote_probe.pathlib.Path
    monkeypatch.setattr(remote_probe.pathlib,'Path',lambda value: tmp_path if value=='/proc' else original_path(value))
    assert task_label(123)==title


@pytest.mark.skipif(__import__('os').name != 'nt', reason='Windows DPAPI wrapper')
def test_credential_only_travels_through_captured_stdout(monkeypatch, capsys):
    calls = []
    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=0, stdout=b'test-password', stderr=b'')
    monkeypatch.setattr(subprocess, 'run', fake_run)
    assert read_credential('credential.clixml') == 'test-password'
    command, kwargs = calls[0]
    assert 'test-password' not in str(command)
    assert 'test-password' not in str(kwargs)
    assert kwargs['capture_output'] is True
    assert capsys.readouterr().out == ''
