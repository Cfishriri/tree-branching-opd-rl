"""CPU replay of the actual queue, model, persistence and evaluation paths. No devices."""
from copy import deepcopy
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import torch
from transformers import Qwen3ForCausalLM

from test_latent_opd_cpu1 import tiny
from w2s.latent_opd import assets, fsdp_step as fs, launch, leases, policy_export as pe
from w2s.latent_opd import runtime_data as rd, student, supervisor as sup, workers
from w2s.latent_opd.eval_runner import publish_file, read_json
from w2s.latent_opd.spec import Protocol, fingerprint


CARDS = tuple('GPU-'+c for c in 'abcd')
P = replace(Protocol(), prompts=2, repeats=2, calibration_size=4, dynamic_ot_steps=(0, 2),
            stride=2, response_cap=12, lr=1e-4)


def document(tmp_path):
    root = tmp_path/'runs/test'
    doc = dict(protocol=asdict(Protocol()), run_id='test', run_dir=str(root), cluster_mode='shared',
               authorized_gpus=list(CARDS), tier='A', runtime=dict(project_root=str(tmp_path),
               shared_root=str(tmp_path/'memory'), disk_gib=300, ram_gib=128))
    publish_file(root/'run.json', dict(run_id='test', manifest_id=fingerprint('launch-v1', doc)))
    publish_file(root/'frozen.json', doc)
    return root, doc


def inputs(tmp_path):
    root, doc = document(tmp_path)
    sky = tmp_path/'sky.json'
    publish_file(sky, [dict(id=str(i), text=f'Compute {i} plus eight?') for i in range(10)])
    panels = {}
    for name, count in assets.PANEL_SIZES.items():
        path = tmp_path/(name+'.json')
        rows = [dict(id=str(i), text=f'{name} value {i}?', gold='42') for i in range(count)]
        if name == 'hmmt_feb26':
            rows[-1].update(id='hmmt26:32', text=(
                r'Find all possible values. For instance, if you believe 0,1, and 2 are the possible values, '
                r'format you reply as \\boxed{0,1,2}'))
        publish_file(path, rows)
        panels[name] = str(path)
    rd.prepare(root, dict(skywork=str(sky), panels=panels, revisions={'skywork': 'v'}), protocol=P, steps=2)
    assert read_json(root/'inputs/panels.json')['hmmt_feb26'][-1]['text'].endswith(r'\\boxed{0,1,2}')
    assert all(set(r) == {'id', 'text'} for r in read_json(root/'inputs/order0.json'))
    return root, doc


def fake_answer(rows):
    return [dict(**r, token_ids=[256, 65, 77, 80+r['rep'], 70, 257, 259], finish_reason='stop') for r in rows]


def test_training_real_qwen_resume_and_dynamic(tmp_path):
    root, doc = inputs(tmp_path)
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        _train_replay(root, doc)
    finally:
        torch.set_num_threads(threads)


def _train_replay(root, doc):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(747)
        actor = student.tiny_qwen('qwen3', vocab_size=260)
        assert isinstance(actor, Qwen3ForCausalLM)
        teacher = [fs.wrap_model(student.tiny_qwen('qwen2', vocab_size=260).eval().requires_grad_(False))
                   for _ in range(2)]
    def bundle():
        return workers.Models(fs.wrap_model(deepcopy(actor), checkpointing=True),
                              fs.wrap_model(student.clone_frozen_reference(actor)), *teacher, tiny(), tiny(True))
    fixed = fake_answer(workers.requests(read_json(root/'inputs/calibration.json'), 0, P, calibration=True))
    publish_file(root/'cal4.json', fixed)
    rd.receipt(root, 'cal4', [root/'cal4.json'])
    models = bundle()
    plan = workers.wave_plan(root, models, fixed, P)
    assert workers.calibrate(root, models, fixed, plan, P) > 0
    assert len(read_json(root/'plan4.json')['diagnostics']) == P.calibration_size
    steps = []
    def sample(snapshot, version, wanted, group):
        steps.append((version.arm, version.step))
        fused = pe.load_fused(actor.config, pe.read_snapshot(snapshot, actor.config, version))
        assert fused.keys() == {s.name for s in pe.schema(actor.config).values()}
        return fake_answer(wanted)
    kwargs = dict(protocol=P, steps=2, exports=(2,), save_every=1, code_sha='fixture',
                  scratch=root/'scratch', model_id={'qwen4': 'rev', 'justrl': 'rev', 'r1_15': 'rev'})
    def outage(step):
        assert step == 1
        raise InterruptedError('power failure')
    with pytest.raises(InterruptedError):
        workers.train(root, 'D0', models, sample, after_commit=outage, **kwargs)
    resumed = bundle()
    assert workers.train(root, 'D0', resumed, sample, **kwargs)
    assert workers.train(root, 'L0', bundle(), sample, **kwargs)
    assert steps == [('D0', 0), ('D0', 1), ('L0', 0), ('L0', 1)]
    assert not torch.equal(actor.lm_head.weight, resumed.actor.lm_head.weight)
    assert torch.equal(actor.lm_head.weight, resumed.reference.lm_head.weight)
    assert not list((root/'scratch').iterdir())
    for arm in rd.ARMS:
        assert rd.verified(root, arm) and rd.verified(root, arm+'@2')
        assert read_json(root/arm/'checkpoints/latest.json')['generation'] == 2
        assert not (root/arm/'checkpoints/gen-1').exists()
        for step in (0, 2):
            for source in ('fixed_cal', 'on_policy'):
                rec = read_json(root/arm/'audit'/f'{source}-{step}.json')
                assert rec['trajectories'] == 4
                if not step and source == 'fixed_cal':
                    assert rec['drift_tv_w0'] == 0
    rd.reports(root, P, evaluation=False)
    assert rd.verified(root, 'dynamic') and read_json(root/'plan4.json')['plan'] == plan.tolist()
    with leases.try_lock(root/'supervisor.lock') as lock:
        recovered = sup.Supervisor(doc, CARDS, Observer(), lock, resume=True)
        assert {'D0', 'L0', 'cal4', 'plan4', 'scale4'} <= recovered.done
        shard = root/'D0/checkpoints/gen-2/rank-0.pt'
        shard.write_bytes(b'broken')
        with pytest.raises(ValueError, match='checkpoint shard'):
            sup.Supervisor(doc, CARDS, Observer(), lock, resume=True)


def test_evaluation_executor_reconciles_grades_and_report(tmp_path):
    root, _ = inputs(tmp_path)
    seen = []
    def generate(rows):
        seen.extend((r['panel'], r['qid'], r['rep']) for r in rows)
        return [dict(panel=r['panel'], qid=r['qid'], rep=r['rep'], seed=r['seed'], token_ids=[42],
                     finish_reason='stop' if r['panel'].startswith('aime') else 'length', seconds=.01) for r in rows]
    def decode(ids):
        return r'</think>\boxed{42}'
    for arm in rd.ARMS:
        path = root/'exports'/(arm+'@300')/'test.json'
        publish_file(path, dict(arm=arm))
        rd.receipt(root, arm+'@300', [path])
        task = arm+'.end'
        assert rd.evaluate(root, task, P, generate, decode)
        (root/'evaluation'/task/'marks.json').unlink()
        assert rd.evaluate(root, task, P, lambda _: pytest.fail('must not resample'), decode)
    assert len(seen) == 7776 and len(set(seen)) == 3888
    rd.reports(root, P, dynamic=False)
    report = read_json(root/'reports/report.json')
    assert report['main']['metrics']['D']['score'] == 1 and report['main']['pair12'] is None


class Observer:
    def __init__(self):
        self.available = 1
        self.extra = {}

    def __call__(self, u):
        pids = self.extra.get(u, () if CARDS.index(u) < self.available else (909,))
        return leases.Observation(u, 300 if not pids else 4000, pids)


class Process:
    seq = 10000000

    def __init__(self, job, env, root):
        self.slot = Path(job['slot'])
        self.slot.mkdir(parents=True)
        self.job = job
        Process.seq += 1
        self.pid = Process.seq
        self.rc = None
        assert env['CUDA_VISIBLE_DEVICES'] == str(job['index']) and 'RANK' not in env
        for fd, path in job['leases']:
            assert os.path.samestat(os.fstat(fd), os.stat(path))
        publish_file(self.slot/'context.json', dict(pid=self.pid, uuid=job['uuid']))
        publish_file(self.slot/'loaded.json', dict(pid=self.pid, uuid=job['uuid'], allocated=100))

    def poll(self):
        if self.rc is not None:
            return self.rc
        if (self.slot/'release').exists() or (self.slot.parent/'abort').exists():
            return 0


def complete(q, key, *, stopped=False):
    job = q.active[key]
    assert (job.attempt/'go').exists()
    if not stopped:
        artifact = job.attempt/'ok'
        publish_file(artifact, True)
        rd.receipt(q.root, key, [artifact])
    for u, rank in job.ranks.items():
        publish_file(rank.slot/'parked.json', dict(pg_destroyed=True, pid=rank.process.pid, uuid=u))


def test_queue_growth_handoff_warning_failure_and_stop(tmp_path):
    root, doc = document(tmp_path)
    observer = Observer()
    with leases.try_lock(root/'supervisor.lock') as lock:
        q = sup.Supervisor(doc, CARDS, observer, lock, spawn=Process)
        assert set(q.tick()['active']) == {'cal4'}
        q.tick()
        complete(q, 'cal4')
        q.tick()
        q.tick()
        assert set(q.active) == {'plan4'}
        complete(q, 'plan4')
        q.tick()
        q.tick()
        assert set(q.active) == {'S0.4.eval'}
        complete(q, 'S0.4.eval')
        observer.available = 2
        q.tick()
        q.tick()
        assert set(q.active) == {'D0'}
        d = q.active['D0']
        observer.extra[CARDS[0]] = (d.ranks[CARDS[0]].process.pid, 9876543)
        observer.available = 4
        q.tick()
        q.tick()
        assert set(q.active) == {'D0', 'scale4'}
        complete(q, 'scale4')
        q.tick()
        q.tick()
        assert (q.parked[CARDS[3]].slot/'release').exists() is False
        q.tick()
        assert set(q.active) == {'D0', 'L0'} and (q.active['L0'].attempt/'go').exists()
        warnings = [json.loads(x) for x in (root/'events.jsonl').read_text().splitlines() if 'WARNING' in x]
        assert len(warnings) == 1 and warnings[0]['pid'] == 9876543
        assert d.ranks[CARDS[0]].process.poll() is None
        d.ranks[CARDS[0]].process.rc = 1
        q.tick()
        q.tick()
        assert q.failed == {'D0'} and set(q.active) == {'L0'}
        assert read_json(root/'failures/D0.json')['retry'] is False
        (root/'STOP').write_text('history')
        assert q.tick()['stop'] and not (q.active['L0'].attempt/'abort').exists()
        complete(q, 'L0', stopped=True)
        for _ in range(4):
            status = q.tick()
        assert status['status'] == 'STOPPED' and not q.parked and (root/'STOP').read_text() == 'history'
        assert read_json(root/'capacity/reservations.json') == {}


def test_launch_live_dispatch_read_only_and_imports(tmp_path, monkeypatch):
    root, _ = document(tmp_path)
    seen = []
    monkeypatch.setattr(sup, 'run_supervisor', lambda doc, devices, resume: seen.append((devices, resume)))
    args = ['launch', '--protocol', str(root/'frozen.json'), '--tier', 'A', '--gpus', CARDS[0], '--resume']
    assert launch.control(args+['--dry-run'])['status'] == 'DRY_RUN' and not seen
    launch.control(args)
    assert seen == [([CARDS[0]], True)]
    subprocess.run([sys.executable, '-B', '-c', 'import sys; import w2s.latent_opd.supervisor; '
                    'assert not set(sys.modules) & {"torch", "torch.cuda", "pynvml", "vllm"}'], check=True)
    wake = Path('scripts/w2s_latent_opd_wake.sh')
    assert b'\r' not in wake.read_bytes() and 'setsid nohup' in wake.read_text() and '--resume' in wake.read_text()
    bash = shutil.which('bash') or 'C:/Program Files/Git/bin/bash.exe'
    if Path(bash).exists():
        subprocess.run([bash, '-n', str(wake)], check=True)


def test_rematch_holds_the_next_gpu_until_confirmed(tmp_path):
    root, doc = document(tmp_path)
    obs = Observer()
    obs.available = 2
    with leases.try_lock(root/'supervisor.lock') as lock:
        q = sup.Supervisor(doc, CARDS, obs, lock, spawn=Process)
        q.done.update({'cal4', 'plan4', 'S0.4.eval', 'D0'})
        q.tick()
        q.tick()
        complete(q, 'scale4')
        q.tick()
        obs.extra[CARDS[0]] = (898989,)
        q.tick()
        assert q.reasons['L0'] == ['residual_or_busy']
        assert not (q.parked[CARDS[1]].slot/'release').exists()
        obs.available = 3
        q.tick()
        assert q.active['L0'].cards == (CARDS[2], CARDS[1])
        q.tick()
        assert not (q.parked[CARDS[1]].slot/'release').exists()
        q.tick()
        assert (q.active['L0'].attempt/'go').exists()
        assert read_json(root/'capacity/reservations.json')['L0']['uuids'] == [CARDS[2], CARDS[1]]
        (root/'STOP').touch()
        complete(q, 'L0', stopped=True)
        for _ in range(4):
            q.tick()
        assert not q.parked


def test_vllm_apply_model_refuses_incomplete_slots(tmp_path):
    from types import SimpleNamespace
    model = student.tiny_qwen('qwen3')
    version = pe.Version('L0', 2, 1, 'v1')
    path = tmp_path/'snap'
    pe.publish(path, model, version)
    slots = pe.schema(model.config)
    def load(stream):
        return {slots[k].name for k, _ in stream}
    target = SimpleNamespace(load_weights=load)
    llm = SimpleNamespace(llm_engine=SimpleNamespace(has_unfinished_requests=lambda: False),
                          apply_model=lambda f: [f(target)])
    pe.apply_snapshot(llm, path, model.config, version)
    target.load_weights = lambda stream: load(stream)-{'model.norm.weight'}
    with pytest.raises(ValueError, match='coverage'):
        pe.apply_snapshot(llm, path, model.config, version)
    target.load_weights = lambda stream: {slot.name for slot in slots.values()}
    with pytest.raises(ValueError, match='coverage'):
        pe.apply_snapshot(llm, path, model.config, version)
    wanted = [dict(id='x', rep=0, seed=3, text='test')]
    for key, value in [('seed', 4), ('token_ids', [258]), ('finish_reason', 'length')]:
        row, = fake_answer(wanted)
        row[key] = value
        with pytest.raises(ValueError):
            workers.validate_outputs(wanted, [row], tiny(), P.response_cap)


@pytest.mark.parametrize('task', ['cal4', 'rollout', 'S0.4.eval'])
def test_co_resident_sampling_is_eager(task, tmp_path, monkeypatch):
    from types import ModuleType
    from w2s.latent_opd import worker_entry as entry

    class Captured(Exception):
        pass

    def construct(**kwargs):
        if task == 'S0.4.eval':
            assert 'enforce_eager' not in kwargs and kwargs['max_model_len'] == 36864
        else:
            assert kwargs['enforce_eager'] is True and kwargs['max_model_len'] == 3072
        raise Captured

    module = ModuleType('vllm')
    module.__version__, module.LLM = '0.11.0', construct
    params = ModuleType('vllm.sampling_params')
    params.RequestOutputKind = object
    monkeypatch.setitem(sys.modules, 'vllm', module)
    monkeypatch.setitem(sys.modules, 'vllm.sampling_params', params)
    monkeypatch.setenv('VLLM_USE_FLASHINFER_SAMPLER', '0')
    monkeypatch.setattr(entry, '_space', lambda *args: None)
    with pytest.raises(Captured):
        entry._inference(dict(task=task), tmp_path, {'models': {'qwen4': 'local'}}, Protocol())


def test_defer_s0_eval_waits_for_arms(tmp_path):
    root, doc = document(tmp_path)
    doc['runtime']['defer_s0_eval'] = True
    publish_file(root/'frozen.json', doc)
    obs = Observer()
    with leases.try_lock(root/'supervisor.lock') as lock:
        q = sup.Supervisor(doc, CARDS, obs, lock, spawn=Process)
        q.done.update({'cal4', 'plan4'})
        state = q.tick()
        assert state['active'] == {} and any('D0' in r and 'L0' in r for r in state['reasons']['S0.4.eval'])
        obs.available = 2
        q.tick()
        q.tick()
        assert set(q.active) == {'D0'}
        complete(q, 'D0')
        for _ in range(4):
            q.tick()
            if 'scale4' in q.active and (q.active['scale4'].attempt/'go').exists():
                break
        assert set(q.active) == {'scale4'}
        complete(q, 'scale4')
        for _ in range(4):
            q.tick()
            if 'L0' in q.active and (q.active['L0'].attempt/'go').exists():
                break
        assert set(q.active) == {'L0'}
        complete(q, 'L0')
        q.done.update({'D0.early', 'D0.end', 'L0.early', 'L0.end'})
        for _ in range(4):
            q.tick()
            if 'S0.4.eval' in q.active and (q.active['S0.4.eval'].attempt/'go').exists():
                break
        assert 'S0.4.eval' in q.active
        (root/'STOP').touch()
        for k in list(q.active):
            complete(q, k, stopped=True)
        for _ in range(4):
            q.tick()
        assert not q.parked


def test_single_gpu_4b_scheduling_and_cpu_adamw_train(tmp_path):
    root, doc = document(tmp_path)
    doc['runtime']['single_gpu_4b'] = True
    doc['runtime']['disk_gib'] = 145
    publish_file(root/'frozen.json', doc)
    obs = Observer()
    with leases.try_lock(root/'supervisor.lock') as lock:
        q = sup.Supervisor(doc, CARDS, obs, lock, spawn=Process)
        q.done.update({'cal4', 'plan4'})
        q.tick()
        q.tick()
        assert set(q.active) == {'D0'} and len(q.active['D0'].cards) == 1
        obs.available = 2
        q.tick()
        q.tick()
        assert set(q.active) == {'D0', 'scale4'} and len(q.active['scale4'].cards) == 1
        complete(q, 'scale4')
        q.tick()
        q.tick()
        assert set(q.active) == {'D0', 'S0.4.eval'}
        (root/'STOP').touch()
        for k in list(q.active):
            complete(q, k, stopped=True)
        for _ in range(4):
            q.tick()
        assert not q.parked

    r2, _ = inputs(tmp_path/'train_case')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(747)
        actor = student.tiny_qwen('qwen3', vocab_size=260)
        teacher = [fs.wrap_model(student.tiny_qwen('qwen2', vocab_size=260).eval().requires_grad_(False))
                   for _ in range(2)]
    models = workers.Models(fs.wrap_model(deepcopy(actor), checkpointing=True),
                            fs.wrap_model(student.clone_frozen_reference(actor)), *teacher, tiny(), tiny(True))
    fixed = fake_answer(workers.requests(read_json(r2/'inputs/calibration.json'), 0, P, calibration=True))
    publish_file(r2/'cal4.json', fixed)
    rd.receipt(r2, 'cal4', [r2/'cal4.json'])
    workers.wave_plan(r2, models, fixed, P)
    def sample(snapshot, version, wanted, group):
        pe.load_fused(actor.config, pe.read_snapshot(snapshot, actor.config, version))
        return fake_answer(wanted)
    assert workers.train(r2, 'D0', models, sample, protocol=P, steps=2, exports=(2,), save_every=1,
                         code_sha='fixture', scratch=r2/'scratch',
                         model_id={'qwen4': 'rev', 'justrl': 'rev', 'r1_15': 'rev'}, cpu_adamw=True)
    assert rd.verified(r2, 'D0') and rd.verified(r2, 'D0@2')
    assert not torch.equal(actor.lm_head.weight, models.actor.lm_head.weight)


def test_save_checkpoints_false_uses_milestone_disk_budget(tmp_path):
    root, doc = document(tmp_path)
    doc['runtime'].update(single_gpu_4b=True, save_checkpoints=False, disk_gib=65)
    publish_file(root/'frozen.json', doc)
    obs = Observer()
    with leases.try_lock(root/'supervisor.lock') as lock:
        q = sup.Supervisor(doc, CARDS, obs, lock, spawn=Process)
        q.done.update({'cal4', 'plan4', 'scale4', 'D0'})
        q.tick()
        q.tick()
        assert set(q.active) == {'L0'}
        (root/'STOP').touch()
        complete(q, 'L0', stopped=True)
        for _ in range(4):
            q.tick()
        assert not q.parked
    r2, _ = inputs(tmp_path/'nockpt')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(747)
        actor = student.tiny_qwen('qwen3', vocab_size=260)
        teacher = [fs.wrap_model(student.tiny_qwen('qwen2', vocab_size=260).eval().requires_grad_(False))
                   for _ in range(2)]
    models = workers.Models(fs.wrap_model(deepcopy(actor), checkpointing=True),
                            fs.wrap_model(student.clone_frozen_reference(actor)), *teacher, tiny(), tiny(True))
    fixed = fake_answer(workers.requests(read_json(r2/'inputs/calibration.json'), 0, P, calibration=True))
    publish_file(r2/'cal4.json', fixed)
    rd.receipt(r2, 'cal4', [r2/'cal4.json'])
    plan = workers.wave_plan(r2, models, fixed, P)
    workers.calibrate(r2, models, fixed, plan, P)
    assert workers.train(r2, 'L0', models, lambda s, v, w, g: fake_answer(w), protocol=P, steps=2, exports=(2,),
                         save_every=1, code_sha='fixture', scratch=r2/'scratch',
                         model_id={'qwen4': 'rev', 'justrl': 'rev', 'r1_15': 'rev'},
                         cpu_adamw=True, save_checkpoints=False)
    assert rd.verified(r2, 'L0') and rd.verified(r2, 'L0@2')
    assert not (r2/'L0/checkpoints/latest.json').exists()


def test_resume_from_checkpoint_into_milestone_only_mode(tmp_path):
    r2, _ = inputs(tmp_path/'resume_nockpt')
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(747)
        actor = student.tiny_qwen('qwen3', vocab_size=260)
        teacher = [fs.wrap_model(student.tiny_qwen('qwen2', vocab_size=260).eval().requires_grad_(False))
                   for _ in range(2)]
    models1 = workers.Models(fs.wrap_model(deepcopy(actor), checkpointing=True),
                             fs.wrap_model(student.clone_frozen_reference(actor)), *teacher, tiny(), tiny(True))
    fixed = fake_answer(workers.requests(read_json(r2/'inputs/calibration.json'), 0, P, calibration=True))
    publish_file(r2/'cal4.json', fixed)
    rd.receipt(r2, 'cal4', [r2/'cal4.json'])
    workers.wave_plan(r2, models1, fixed, P)
    # Phase 1: train with steps=2, stop cleanly after step 1 (saving gen-1 under prior code_sha)
    def stop_after_step1(step):
        if step == 1:
            (r2/'STOP').touch()
    assert not workers.train(r2, 'D0', models1, lambda s, v, w, g: fake_answer(w), protocol=P, steps=2, exports=(2,),
                             save_every=1, code_sha='sha_r05', scratch=r2/'scratch1', after_commit=stop_after_step1,
                             model_id={'qwen4': 'rev', 'justrl': 'rev', 'r1_15': 'rev'},
                             cpu_adamw=True, save_checkpoints=True)
    assert (r2/'D0/checkpoints/gen-1/COMMITTED').is_file()
    (r2/'STOP').unlink()
    # Phase 2: resume from gen-1 to step 2 with save_checkpoints=False using resume_code_sha='sha_r05'
    models2 = workers.Models(fs.wrap_model(deepcopy(actor), checkpointing=True),
                             fs.wrap_model(student.clone_frozen_reference(actor)), *teacher, tiny(), tiny(True))
    assert workers.train(r2, 'D0', models2, lambda s, v, w, g: fake_answer(w), protocol=P, steps=2, exports=(2,),
                         save_every=1, code_sha='sha_r05', scratch=r2/'scratch2',
                         model_id={'qwen4': 'rev', 'justrl': 'rev', 'r1_15': 'rev'},
                         cpu_adamw=True, save_checkpoints=False)
    assert rd.verified(r2, 'D0') and rd.verified(r2, 'D0@2')
    assert not (r2/'D0/checkpoints/gen-2').exists()
    assert read_json(r2/'D0/progress.json')['step'] == 2


def test_eval_teachers_schedules_and_binds_teacher_models(tmp_path, monkeypatch):
    from types import ModuleType
    from w2s.latent_opd import worker_entry as entry

    root, doc = document(tmp_path)
    doc['runtime'].update(eval_teachers=True, single_gpu_4b=True, save_checkpoints=False)
    doc['tier'] = 'B'
    publish_file(root/'frozen.json', doc)
    obs = Observer()
    with leases.try_lock(root/'supervisor.lock') as lock:
        q = sup.Supervisor(doc, CARDS, obs, lock, spawn=Process)
        q.done.update({'cal4', 'plan4', 'scale4'})
        q.failed.update({'D0', 'L0', 'S0.4.eval'})
        q.tick()
        q.tick()
        assert set(q.active) == {'justrl.eval'} and len(q.active['justrl.eval'].cards) == 1
        complete(q, 'justrl.eval')
        for _ in range(4):
            q.tick()
            if 'r1_15.eval' in q.active and (q.active['r1_15.eval'].attempt/'go').exists():
                break
        assert set(q.active) == {'r1_15.eval'}
        (root/'STOP').touch()
        complete(q, 'r1_15.eval', stopped=True)
        for _ in range(4):
            q.tick()
        assert not q.parked

    # Verify _inference loads the exact teacher model path & space for justrl.eval / r1_15.eval
    class Captured(Exception):
        pass

    seen = []

    def construct(**kwargs):
        seen.append(kwargs['model'])
        raise Captured

    module = ModuleType('vllm')
    module.__version__, module.LLM = '0.11.0', construct
    params = ModuleType('vllm.sampling_params')
    params.RequestOutputKind = object
    monkeypatch.setitem(sys.modules, 'vllm', module)
    monkeypatch.setitem(sys.modules, 'vllm.sampling_params', params)
    monkeypatch.setenv('VLLM_USE_FLASHINFER_SAMPLER', '0')
    seen_keys = []
    monkeypatch.setattr(entry, '_space', lambda k, cfg: seen_keys.append(k))
    cfg = {'models': {'qwen4': '/m/q4', 'justrl': '/m/j', 'r1_15': '/m/r1'}}
    r_in, _ = inputs(tmp_path/'manifest_check')
    for task, key, path in (('justrl.eval', 'justrl', '/m/j'), ('r1_15.eval', 'r1_15', '/m/r1')):
        with pytest.raises(Captured):
            entry._inference(dict(task=task), tmp_path, cfg, Protocol())
        assert seen_keys[-1] == key and seen[-1] == path
        m = rd.eval_manifest(r_in, task, Protocol())
        assert m.weights == key and len(m.blocks) > 0


@pytest.fixture
def tiny_alignment():
    from test_latent_opd_cpu3 import models, SP, TP
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(774)
            args = models('qwen3', checkpointing=True)
            batches = []
            for i, depth in enumerate((0, 2)):
                routes = [fs.Route(replace(SP, question=str(i)), replace(TP, question=str(i)),
                                   (20, 2, j+3, *([8, 9] if i else []), 21, 22)) for j in range(4)]
                for k in (0, 2):
                    batches.append(fs.Microbatch(tuple(routes[k:k+2]), ((0, depth), (1, depth), (1, depth))))
            yield args, batches, replace(P, repeats=4, stride=1)
    finally:
        torch.set_num_threads(threads)


def _vector(loss, params):
    grad = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=True)
    return torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for p, g in zip(params, grad)])


def _abc(d, r):
    return torch.stack([d @ d, r @ r, d @ r])


@pytest.mark.parametrize('rho, anchor', [(.7, False), (.7, True), (0., False)])
def test_dynamic_align_qwen_reference_and_replay_count(tiny_alignment, monkeypatch, rho, anchor):
    from w2s.latent_opd.objective import KLController
    args, batches, protocol = tiny_alignment
    actor = args[0]
    assert actor.model.embed_tokens.weight is actor.lm_head.weight
    params = list(actor.parameters())
    assert len(params) == len(set(params))
    scored = [fs.score_batch(*args, batch, protocol=protocol) for batch in batches]
    alpha = KLController().before_step([b.direct.coefficients for b in scored])
    losses = [fs.replay(actor, b, alpha=alpha, global_tokens=48, global_responses=8) for b in scored]
    d, r = (sum(x) for x in zip(*losses))
    pd, pr = (sum(x) for x in zip(*losses[:2]))
    probe = _abc(_vector(pd, params), _vector(pr, params))
    full = _abc(_vector(d, params), _vector(r, params))
    a, b, c = (full if anchor else probe).tolist()
    lam = min(86.91, rho*(a/b)**.5)
    gamma = 1 + lam*max(0., -c/a)
    expected = _vector(gamma*d+lam*r, params)
    norm = expected.norm().item()
    clip = min(1., 1/(norm+1e-6))
    calls = []
    replay = fs.replay
    def record(model, batch, **kw):
        calls.append((batch.layouts[0].question, kw.get('term', 'both')))
        return replay(model, batch, **kw)
    monkeypatch.setattr(fs, 'replay', record)
    info = fs.train_step(*args, batches, torch.optim.SGD(params, lr=0.), KLController(),
                         protocol=protocol, scale=86.91, step=1 if anchor else 2,
                         dynamic_align_rho=rho, dynamic_align_probe_q=1)
    terms = [('0', 'direct')]*2+[('0', 'relation')]*2
    assert calls == terms+([('1', 'direct')]*2+[('1', 'relation')]*2 if anchor else [('1', 'both')]*2)
    assert info['grad_scope'] == ('full' if anchor else 'probe') and info['n_probe_q'] == 1
    assert info['global_tokens'] == 48 and info['global_responses'] == 8
    assert info['alpha'] == alpha and info['replay_s'] >= 0
    for key, value in dict(grad_norm_opd=a**.5, grad_norm_rel=b**.5, grad_cos=c/(a*b)**.5,
                           eff_lambda=lam, gamma=gamma, clip_factor=clip, grad_norm=norm,
                           raw_ratio=86.91*(b/a)**.5).items():
        assert info[key] == pytest.approx(value, rel=1e-7, abs=1e-10)
    assert info['proj_ratio'] <= rho+1e-9 and info['proj_cos'] >= 1/(1+rho*rho)**.5-1e-9
    if anchor:
        assert info['probe_abc'] == pytest.approx(probe.tolist())
        assert info['full_abc'] == pytest.approx(full.tolist())
    else:
        assert 'full_abc' not in info and 'probe_abc' not in info
    actual = torch.cat([p.grad.flatten() for p in params])
    torch.testing.assert_close(actual, expected*clip, rtol=2e-6, atol=2e-9)


@pytest.mark.parametrize('d,r', [([1., 0.], [0., 4.]), ([1., 0.], [4., 0.]), ([1., 0.], [-4., 0.]),
                                ([1., 0.], [-2., 2.]), ([0., 0.], [1., 2.]), ([2., 0.], [0., 0.])])
def test_alignment_directions_and_degenerate(d, r):
    d, r = torch.tensor(d), torch.tensor(r)
    info = fs._alignment(_abc(d, r).tolist(), 86.91, .7)
    p = torch.nn.Parameter(torch.zeros_like(d))
    p.grad = r.clone()
    fs._blend_grads([p], [d.clone()], info['gamma'], info['eff_lambda'])
    if not d.norm() or not r.norm():
        assert info['gamma'] == 1 and info['eff_lambda'] == 0 and info['grad_cos'] is None
        torch.testing.assert_close(p.grad, d)
    else:
        correction = r - min(0., float(d @ r/(d @ d)))*d
        torch.testing.assert_close(p.grad, d+.7*d.norm()/r.norm()*correction)
        assert info['proj_ratio'] == pytest.approx(float((p.grad-d).norm()/d.norm()), abs=1e-6)
        assert info['proj_cos'] == pytest.approx(float(d @ p.grad/(d.norm()*p.grad.norm())))
    with pytest.raises(FloatingPointError):
        fs._alignment([1., float('inf'), 0.], 1., .7)
    assert fs._alignment([4., 1., -1.], .01, .7)['eff_lambda'] == .01


def test_two_rank_alignment_varying_depth_and_token_counts(tiny_alignment):
    # CPU oracle of FSDP's AVG reduce-scatter followed by a single SUM of shard ABC.
    args, batches, protocol = tiny_alignment
    actor = args[0]
    params = list(actor.parameters())
    local = []
    for rank in range(2):
        group = batches[2*rank:2*rank+2]
        def total(x):
            assert x.tolist() == [20+8*rank, 4, 2, 4]
            return x.new_tensor([48, 8, 4, 8])
        counts = fs._global_counts(group, 2, total, params[0].device)
        scored = [fs.score_batch(*args, batch, protocol=protocol) for batch in group]
        pair = []
        for term in ('direct', 'relation'):
            actor.zero_grad(set_to_none=True)
            for b in scored:
                fs.replay(actor, b, alpha=2., term=term, **counts).backward()
            assert all(p.grad is not None for p in params)  # includes the unsampled tail and final norm
            if not rank and term == 'relation':
                assert not actor.model.layers[-1].mlp.up_proj.weight.grad.any()
            pair.append(torch.cat([p.grad.flatten() for p in params]))
        local.append(torch.stack(pair))
    d, r = torch.stack(local).mean(0)
    shards = list(zip(d.chunk(2), r.chunk(2)))
    for rank, (gd, gr) in enumerate(shards):
        p = torch.nn.Parameter(torch.zeros_like(gd))
        p.grad = gr.clone()
        calls = []
        def reduce(x):
            calls.append(x)
            torch.testing.assert_close(x, _abc(gd, gr))
            return x+_abc(*shards[1-rank])
        abc = fs._gradient_abc([p], [gd], reduce)
        assert len(calls) == 1 and calls[0].dtype == torch.float64 and calls[0].shape == (3,)
        assert abc == pytest.approx(_abc(d, r).tolist())
        info = fs._alignment(abc, 86.91, .7)
        fs._blend_grads([p], [gd.clone()], info['gamma'], info['eff_lambda'])
        torch.testing.assert_close(p.grad, (info['gamma']*d+info['eff_lambda']*r).chunk(2)[rank])


@pytest.mark.parametrize('count', [0, 2, 4])
def test_eval_block_order_early_shards(tmp_path, count):
    root, doc = inputs(tmp_path)
    cfg = doc['runtime']
    cfg['sharded_early_eval'] = count
    publish_file(root/'frozen.json', doc)
    rd.receipt(root, 'L0@100', [root/'run.json'])
    tasks = rd.early_shards(rd.early_shard_count(cfg)) or ('L0.early',)
    panels = ('aime24', 'aime25', 'aime26')
    full = rd.eval_manifest(root, 'L0.early', P).blocks
    assert [b.key for b in full] == [f'{p}-{rep}-{i}' for rep in (0, 8) for p in panels for i in range(0, 30, 5)]
    original = [rd.eval_manifest(root, task, P) for task in tasks]
    cfg['eval_block_order'] = 'legacy'
    publish_file(root/'frozen.json', doc)
    assert [rd.eval_manifest(root, task, P) for task in tasks] == original
    cfg['eval_block_order'] = 'panel_round_robin'
    publish_file(root/'frozen.json', doc)
    seen = set()
    for shard, task in enumerate(tasks):
        current = rd.eval_manifest(root, task, P)
        assert set(current.blocks) == set(original[shard].blocks)
        assert not seen.intersection(current.blocks)
        seen.update(current.blocks)
        expected = []
        for rep in (0, 8):
            if count == 4:
                # Per-half legacy membership is either AABCC or ABBC.
                half = [b.key for b in full[shard::4] if b.requests[0].rep == rep]
                order = (0, 2, 3, 1, 4) if len(half) == 5 else (0, 1, 3, 2)
                expected.extend(half[i] for i in order)
            else:
                starts = range(0, 30, 5) if not count else range(shard*15, shard*15+15, 5)
                expected.extend(f'{p}-{rep}-{i}' for i in starts for p in panels)
        assert [b.key for b in current.blocks] == expected
    assert seen == set(full)


@pytest.mark.parametrize('task, version', [('L0.end', 'L0@300'), ('D0.curve40', 'D0@40')])
def test_eval_block_order_end_and_curve(tmp_path, task, version):
    root, doc = inputs(tmp_path)
    rd.receipt(root, version, [root/'run.json'])
    legacy = rd.eval_manifest(root, task, P)
    doc['runtime']['eval_block_order'] = 'panel_round_robin'
    publish_file(root/'frozen.json', doc)
    current = rd.eval_manifest(root, task, P)
    assert replace(current, blocks=legacy.blocks) == legacy and set(current.blocks) == set(legacy.blocks)
    panels = tuple(assets.PANEL_SIZES)
    halves = [(0, panels[:2])] if '.curve' in task else [(0, panels), (8, panels), (16, panels[:3])]
    assert [b.key for b in current.blocks] == [
        f'{p}-{rep}-{i}' for rep, group in halves for i in range(0, 33, 5) for p in group if i < assets.PANEL_SIZES[p]]


def test_eval_block_order_validation_before_dry_run_and_manifest(tmp_path):
    root, doc = document(tmp_path)
    args = ['--protocol', str(root/'frozen.json'), '--tier', 'A', '--gpus', CARDS[0], '--dry-run']
    for order in ('legacy', 'panel_round_robin'):
        doc['runtime']['eval_block_order'] = order
        publish_file(root/'frozen.json', doc)
        assert launch.control(args)['status'] == 'DRY_RUN'
    for invalid in ('panel_first', None, False):
        doc['runtime']['eval_block_order'] = invalid
        publish_file(root/'frozen.json', doc)
        with pytest.raises(ValueError, match='eval_block_order'):
            launch.control(args)
        with pytest.raises(ValueError, match='eval_block_order'):
            rd.eval_manifest(root, 'L0.early', P)  # even before inputs or exports exist


def test_sharded_manifest_independent_receipts_and_recovery(tmp_path):
    root, doc = inputs(tmp_path)
    doc['runtime']['sharded_early_eval'] = True
    publish_file(root/'frozen.json', doc)
    export = root/'exports/L0@100/manifest.json'
    publish_file(export, dict(identity=dict(arm='L0', step=100), tensors=[]))
    rd.receipt(root, 'L0@100', [export])
    full = rd.eval_manifest(root, 'L0.early', P)
    shards = [rd.eval_manifest(root, key, P) for key in rd.EARLY_SHARDS]
    assert len(full.blocks) == 36 and all(m.weights == 'L0@100' for m in shards)
    records = [{r for b in m.blocks for r in b.requests} for m in shards]
    assert not records[0] & records[1] and all(len(x) == 720 for x in records)
    assert set.union(*records) == {r for b in full.blocks for r in b.requests}
    for i, manifest in enumerate(shards):
        assert manifest.blocks == tuple(b for n, b in enumerate(full.blocks) if (n//3)%2 == i)
        assert len(manifest.blocks) == 18
        assert all((r.rep < 8) == (j < 9) for j, b in enumerate(manifest.blocks) for r in b.requests)
        for half in (0, 9):
            for year in ('aime24', 'aime25', 'aime26'):
                assert sum(b.requests[0].panel == year for b in manifest.blocks[half:half+9]) == 3
    def generate(rows):
        return [dict(panel=r['panel'], qid=r['qid'], rep=r['rep'], seed=r['seed'], token_ids=[42],
                     finish_reason='stop', seconds=.01) for r in rows]
    for key in rd.EARLY_SHARDS:
        assert rd.evaluate(root, key, P, generate, lambda ids: r'</think>\boxed{42}')
        assert len(read_json(root/'evaluation'/key/'marks.json')['graded']) == 18
        assert rd.verified(root, key)
    assert not (root/'evaluation/L0.early').exists()
    with leases.try_lock(root/'supervisor.lock') as lock:
        q = sup.Supervisor(doc, CARDS[:2], Observer(), lock, spawn=Process, resume=True)
        assert 'L0.early' not in q.keys and set(rd.EARLY_SHARDS) <= q.done


def _staged_supervisor(doc, obs, lock, spawn=Process):
    doc['runtime'].update(staged_multi_gpu_acquire=True, sharded_early_eval=True)
    q = sup.Supervisor(doc, CARDS[:2], obs, lock, spawn=spawn)
    q.done.update({'cal4', 'plan4', 'scale4', 'D0', 'S0.4.eval'})
    return q


def test_staged_join_and_two_parked_shards_one_gate(tmp_path, monkeypatch):
    # Physical device order need not match the UUID collation order.
    monkeypatch.setattr(sys.modules[__name__], 'CARDS', tuple(reversed(CARDS)))
    root, doc = document(tmp_path)
    obs = Observer()
    delayed = {}
    def spawn(spec, env, directory):
        proc = Process(spec, env, directory)
        if spec['task'] == 'L0' or spec['task'] == rd.EARLY_SHARDS[0]:
            file = proc.slot/'loaded.json'
            delayed[spec['task'], spec['rank']] = file, read_json(file)
            file.unlink()
        return proc
    with leases.try_lock(root/'supervisor.lock') as lock:
        q = _staged_supervisor(doc, obs, lock, spawn)
        assert q.tick()['active_loaded'] == {'L0': []}
        job = q.active['L0']
        first, second = CARDS[:2]
        assert job.cards == (first,) and job.ranks[first].process.job['world'] == 2
        assert read_json(q.book.path)['L0'] == dict(uuids=[first], disk=121, ram=64)
        assert not (job.attempt/'go').exists()
        publish_file(*delayed['L0', 0])
        assert q.tick()['active_loaded'] == {'L0': [first]}
        assert not (job.attempt/'go').exists()
        obs.available = 2
        assert q.tick()['active_loaded'] == {'L0': [first]}
        assert job.cards == (first, second) and job.ranks[second].process.job['rank'] == 1
        assert job.ranks[second].process.job['world'] == 2 and not (job.attempt/'go').exists()
        assert read_json(q.book.path)['L0'] == dict(uuids=[first, second], disk=121, ram=64)
        publish_file(*delayed['L0', 1])
        assert q.tick()['active_loaded'] == {'L0': [first, second]}
        assert (job.attempt/'go').is_file()
        artifact = root/'exports/L0@100/ok'
        publish_file(artifact, True)
        rd.receipt(root, 'L0@100', [artifact])
        complete(q, 'L0')
        assert set(q.tick()['active']) == set(rd.EARLY_SHARDS)
        a, b = [q.active[key] for key in rd.EARLY_SHARDS]
        assert a.cards == (first,) and b.cards == (second,)
        assert all(shard.lease.handles[u] is job.lease.handles[u] for u, shard in ((first, a), (second, b)))
        assert (job.ranks[first].slot/'release').is_file() and not (job.ranks[second].slot/'release').exists()
        assert q.transfer == a.key and not (a.attempt/'go').exists()
        q.tick()
        assert not (job.ranks[second].slot/'release').exists() and not b.ranks
        publish_file(*delayed[a.key, 0])
        q.tick()
        assert (a.attempt/'go').is_file() and (job.ranks[second].slot/'release').is_file()
        assert (b.attempt/'go').is_file() and q.transfer is None
        events = [json.loads(line) for line in (root/'events.jsonl').read_text().splitlines()]
        assert [(e['event'], e['uuid']) for e in events if e['event'] in ('release_grant', 'model_shard_loaded')] == [
            ('release_grant', first), ('model_shard_loaded', first),
            ('release_grant', second), ('model_shard_loaded', second)]
        for key in rd.EARLY_SHARDS:
            complete(q, key)
        for _ in range(4):
            q.tick()
        assert not q.parked and not q.active and read_json(q.book.path) == {}
        assert all(h.closed for h in job.lease.handles.values())


@pytest.mark.parametrize('stop', [False, True])
def test_staged_partial_abort_releases_uuid(tmp_path, stop):
    root, doc = document(tmp_path)
    obs = Observer()
    with leases.try_lock(root/'supervisor.lock') as lock:
        q = _staged_supervisor(doc, obs, lock)
        q.tick()
        job = q.active['L0']
        if stop:
            (root/'STOP').touch()
        else:
            job.ranks[CARDS[0]].process.rc = 1
        state = q.tick()
        assert not q.active and not state['active_loaded'] and not (job.attempt/'go').exists()
        assert (job.attempt/'abort').exists() and read_json(q.book.path) == {}
        assert job.lease.handles[CARDS[0]].closed and ('L0' in q.failed) != stop


def test_dynamic_align_cpu_adamw_metrics_and_resume_identity(tmp_path):
    root, _ = inputs(tmp_path)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(747)
        actor = student.tiny_qwen('qwen3', vocab_size=260)
        teachers = [fs.wrap_model(student.tiny_qwen('qwen2', vocab_size=260).eval().requires_grad_(False))
                    for _ in range(2)]
    models = workers.Models(fs.wrap_model(deepcopy(actor), checkpointing=True),
                            fs.wrap_model(student.clone_frozen_reference(actor)), *teachers, tiny(), tiny(True))
    fixed = fake_answer(workers.requests(read_json(root/'inputs/calibration.json'), 0, P, calibration=True))
    publish_file(root/'cal4.json', fixed)
    plan = workers.wave_plan(root, models, fixed, P)
    workers.calibrate(root, models, fixed, plan, P)
    def sample(snapshot, version, wanted, group):
        return fake_answer(wanted)
    kw = dict(protocol=P, steps=2, exports=(2,), save_every=1, code_sha='fixture', scratch=root/'scratch',
              model_id={'qwen4': 'rev', 'justrl': 'rev', 'r1_15': 'rev'}, cpu_adamw=True,
              dynamic_align_rho=.7, dynamic_align_probe_q=1, dynamic_align_anchor_steps=[1])
    assert workers.train(root, 'L0', models, sample, **kw)
    v2 = read_json(root/'L0/steps/1.json')
    science = P.science_id(split_id=read_json(root/'inputs/split.json')['split_id'],
                           revisions=kw['model_id'], implementation=kw['code_sha'])
    old_id = fingerprint('train', [science, 'L0', workers.PAIR_SEEDS[0], 2, plan.tolist(),
        read_json(root/'scale4.json')['lambda_1to1'], read_json(root/'inputs/order0.json'),
        dict(dynamic_align_rho=.7, dynamic_align_probe_q=1, dynamic_align_anchor_steps=(1,))])
    assert read_json(root/'L0/checkpoints/latest.json')['run'] == old_id
    assert 'band_telemetry' not in v2 and 'm3_shadow_z_next' not in v2
    assert v2['grad_scope'] == 'full' and v2['n_probe_q'] == 1
    assert set(('grad_norm_opd', 'grad_norm_rel', 'grad_cos', 'eff_lambda', 'gamma', 'raw_ratio',
                'proj_ratio', 'proj_cos', 'clip_factor', 'replay_s', 'probe_abc', 'full_abc')) <= v2.keys()
    last = read_json(root/'L0/steps/2.json')
    assert last == read_json(root/'L0/progress.json') and last['grad_scope'] == 'probe'
    assert workers.train(root, 'L0', models, sample, **kw)
    for change in (dict(dynamic_align_rho=None), dict(dynamic_align_rho=.5),
                   dict(dynamic_align_probe_q=2), dict(dynamic_align_anchor_steps=[])):
        with pytest.raises(ValueError):
            workers.train(root, 'L0', models, sample, **(kw | change))


def test_flock_retry_handles_transient_eio_not_contention(monkeypatch):
    import errno
    from types import SimpleNamespace
    calls = []
    def fake_flock(fd, op):
        calls.append((fd, op))
        if len(calls) <= 2:
            raise OSError(errno.EIO, 'transient lustre flock EIO')
    monkeypatch.setitem(sys.modules, 'fcntl', SimpleNamespace(flock=fake_flock))
    leases.flock_retry(7, 6, attempts=5, delay=0.0)
    assert len(calls) == 3

    calls.clear()
    def busy_flock(fd, op):
        calls.append((fd, op))
        raise OSError(errno.EAGAIN, 'locked by peer')
    monkeypatch.setitem(sys.modules, 'fcntl', SimpleNamespace(flock=busy_flock))
    with pytest.raises(OSError) as exc:
        leases.flock_retry(7, 6, attempts=5, delay=0.0)
    assert exc.value.errno == errno.EAGAIN and len(calls) == 1


def test_four_gpu_sharded_eval_manifest_and_recovery(tmp_path):
    root, doc = inputs(tmp_path)
    doc['runtime']['sharded_early_eval'] = 4
    publish_file(root/'frozen.json', doc)
    export = root/'exports/L0@100/manifest.json'
    publish_file(export, dict(identity=dict(arm='L0', step=100), tensors=[]))
    rd.receipt(root, 'L0@100', [export])
    full = rd.eval_manifest(root, 'L0.early', P)
    shards = [rd.eval_manifest(root, key, P) for key in rd.EARLY_SHARDS_4]
    assert len(full.blocks) == 36 and all(m.weights == 'L0@100' for m in shards)
    records = [{r for b in m.blocks for r in b.requests} for m in shards]
    assert all(len(x) == 360 for x in records)
    assert sum(len(x) for x in records) == len(set.union(*records)) == 1440
    assert set.union(*records) == {r for b in full.blocks for r in b.requests}
    expected_first_half = (5, 5, 4, 4)
    for i, manifest in enumerate(shards):
        assert len(manifest.blocks) == 9
        k = expected_first_half[i]
        assert all((r.rep < 8) == (j < k) for j, b in enumerate(manifest.blocks) for r in b.requests)
    def generate(rows):
        return [dict(panel=r['panel'], qid=r['qid'], rep=r['rep'], seed=r['seed'], token_ids=[42],
                     finish_reason='stop', seconds=.01) for r in rows]
    for key in rd.EARLY_SHARDS_4:
        assert rd.evaluate(root, key, P, generate, lambda ids: r'</think>\boxed{42}')
        assert len(read_json(root/'evaluation'/key/'marks.json')['graded']) == 9
        assert rd.verified(root, key)
    with leases.try_lock(root/'supervisor.lock') as lock:
        q = sup.Supervisor(doc, CARDS[:4], Observer(), lock, spawn=Process, resume=True)
        assert 'L0.early' not in q.keys and set(rd.EARLY_SHARDS_4) <= q.done


def test_four_gpu_train_staged_2plus2_and_four_parked_shards_one_gate(tmp_path):
    root, doc = document(tmp_path)
    doc['runtime'].update(train_gpus=4, staged_multi_gpu_acquire=True, sharded_early_eval=4)
    obs = Observer()
    obs.available = 2
    delayed = {}
    def spawn(spec, env, directory):
        proc = Process(spec, env, directory)
        if spec['task'] == 'L0' or spec['task'] in rd.EARLY_SHARDS_4[:3]:
            file = proc.slot/'loaded.json'
            delayed[spec['task'], spec['rank']] = file, read_json(file)
            file.unlink()
        return proc
    with leases.try_lock(root/'supervisor.lock') as lock:
        q = sup.Supervisor(doc, CARDS[:4], obs, lock, spawn=spawn)
        q.done.update({'cal4', 'plan4', 'scale4', 'D0', 'S0.4.eval'})
        assert q.tick()['active_loaded'] == {'L0': []}
        job = q.active['L0']
        assert job.world == 4 and len(job.cards) == 2 and job.cards == CARDS[:2]
        assert read_json(q.book.path)['L0'] == dict(uuids=list(CARDS[:2]), disk=121, ram=128)
        assert not (job.attempt/'go').exists()
        for r in (0, 1):
            publish_file(*delayed['L0', r])
        assert q.tick()['active_loaded'] == {'L0': list(CARDS[:2])}
        assert not (job.attempt/'go').exists()
        obs.available = 4
        assert q.tick()['active_loaded'] == {'L0': list(CARDS[:2])}
        assert job.cards == CARDS[:4] and len(job.ranks) == 4
        assert read_json(q.book.path)['L0'] == dict(uuids=list(CARDS[:4]), disk=121, ram=128)
        assert not (job.attempt/'go').exists()
        for r in (2, 3):
            publish_file(*delayed['L0', r])
        assert q.tick()['active_loaded'] == {'L0': list(CARDS[:4])}
        assert (job.attempt/'go').is_file()
        artifact = root/'exports/L0@100/ok'
        publish_file(artifact, True)
        rd.receipt(root, 'L0@100', [artifact])
        complete(q, 'L0')
        assert set(q.tick()['active']) == set(rd.EARLY_SHARDS_4)
        shards = [q.active[key] for key in rd.EARLY_SHARDS_4]
        for u, shard in zip(CARDS[:4], shards):
            assert shard.cards == (u,) and shard.lease.handles[u] is job.lease.handles[u]
        # Single gate open at a time across all 4 cards
        assert (job.ranks[CARDS[0]].slot/'release').is_file()
        assert not any((job.ranks[u].slot/'release').is_file() for u in CARDS[1:4])
        for idx, key in enumerate(rd.EARLY_SHARDS_4[:3]):
            publish_file(*delayed[key, 0])
            q.tick()
            assert (shards[idx].attempt/'go').is_file()
            assert (job.ranks[CARDS[idx+1]].slot/'release').is_file()
        assert (shards[3].attempt/'go').is_file() and q.transfer is None
        events = [json.loads(line) for line in (root/'events.jsonl').read_text().splitlines()]
        assert [(e['event'], e['uuid']) for e in events if e['event'] in ('release_grant', 'model_shard_loaded')] == [
            item for u in CARDS[:4] for item in (('release_grant', u), ('model_shard_loaded', u))]
        for key in rd.EARLY_SHARDS_4:
            complete(q, key)
        for _ in range(8):
            q.tick()
        assert not q.parked and not q.active and read_json(q.book.path) == {}
        assert all(h.closed for h in job.lease.handles.values())


def test_aligned_replay_binds_persistent_params_after_fsdp2_root_reshard(tiny_alignment, monkeypatch):
    from w2s.latent_opd.objective import KLController
    args, batches, protocol = tiny_alignment
    actor = args[0]
    persistent_params = list(actor.parameters())
    opt = torch.optim.SGD(persistent_params, lr=0.)
    # Simulate PyTorch 2.8 FSDP2 root reshard_after_forward=False:
    # before first backward, actor.parameters() yields a temporary unsharded Parameter for root.
    real_embed = actor.model.embed_tokens.weight
    temp_embed = torch.nn.Parameter(real_embed.detach().clone())
    orig_params = actor.parameters
    orig_named = actor.named_parameters
    resharded = {'done': False}
    orig_replay = fs.replay

    def fake_params(recurse=True):
        for p in orig_params(recurse=recurse):
            yield temp_embed if (not resharded['done'] and p is real_embed) else p

    def fake_replay(model, batch, **kw):
        out = orig_replay(model, batch, **kw)
        resharded['done'] = True
        return out

    def fake_named(*args, **kwargs):
        for name, p in orig_named(*args, **kwargs):
            yield name, temp_embed if not resharded['done'] and p is real_embed else p

    monkeypatch.setattr(actor, 'parameters', fake_params)
    monkeypatch.setattr(actor, 'named_parameters', fake_named)
    monkeypatch.setattr(fs, 'replay', fake_replay)
    info = fs.train_step(*args, batches, opt, KLController(), protocol=protocol, scale=86.91,
                         step=1, dynamic_align_rho=.7, dynamic_align_probe_q=1, dynamic_align_band_telemetry=True)
    a, b, c = info['full_abc']
    lam, gamma = info['eff_lambda'], info['gamma']
    expected_norm = (gamma*gamma*a + lam*lam*b + 2*gamma*lam*c) ** .5
    assert info['grad_norm'] == pytest.approx(expected_norm, rel=1e-6)
    assert real_embed.grad is not None and temp_embed.grad is None
    assert info['band_telemetry']['root']['A'] > 0
    assert info['probe_abc'] != info['full_abc']
    assert [sum(b[k] for b in info['band_telemetry'].values()) for k in 'ABC'] == info['full_abc']


def test_worker_entry_l0_runtime_options(tmp_path, monkeypatch):
    from unittest.mock import MagicMock
    from transformers import AutoModelForCausalLM
    from w2s.latent_opd import worker_entry as entry
    monkeypatch.setattr(torch.cuda, 'set_device', lambda _: None)
    monkeypatch.setattr(AutoModelForCausalLM, 'from_pretrained', MagicMock())
    monkeypatch.setattr(entry, '_loaded', lambda job: None)
    monkeypatch.setattr(entry, '_spaces', lambda cfg: (None, None))
    monkeypatch.setattr(fs, 'wrap_model', lambda obj, **kw: obj)
    train = MagicMock()
    monkeypatch.setattr(workers, 'train', train)
    cfg = dict(models=dict(qwen4='', justrl='', r1_15=''), code_sha='fixture', model_revisions={})
    job = dict(task='L0', rank=0, world=1, scratch=tmp_path)
    entry._training(job, tmp_path, cfg, Protocol())
    defaults = train.call_args.kwargs
    assert defaults['selection'] == 'jsd' and defaults['dynamic_align_schedule'] is None
    assert not defaults['dynamic_align_band_telemetry'] and defaults['export_steps'] is None
    assert defaults['keep_checkpoint_steps'] == ()
    options = dict(selection='fixed', dynamic_align_schedule='cosine_m2', dynamic_align_band_telemetry=True,
                   export_steps=[40, 100], keep_checkpoint_steps=[40])
    cfg.update(**options, train_steps=100, dynamic_align_rho=.7, dynamic_align_probe_q=64, save_checkpoints=False)
    entry._training(job, tmp_path, cfg, Protocol())
    actual = train.call_args.kwargs
    assert actual['steps'] == 100 and actual['dynamic_align_probe_q'] == 64 and not actual['save_checkpoints']
    assert actual['export_steps'] == (40, 100) and actual['keep_checkpoint_steps'] == (40,)
    assert actual['selection'] == 'fixed' and actual['dynamic_align_schedule'] == 'cosine_m2'
    assert actual['dynamic_align_band_telemetry'] is True
    entry._training(dict(job, task='D0'), tmp_path, cfg, Protocol())
    assert not options.keys() & train.call_args.kwargs.keys()


@pytest.mark.parametrize('steps', [2, 50, 100, 300])
def test_cosine_m2_exact_endpoints(steps):
    values = [fs._cosine_m2(t, steps) for t in range(1, steps+1)]
    assert values[0] == 1. and values[-1] == 0.
    assert all(a > b for a, b in zip(values, values[1:]))
    assert math.fsum(values)/steps == pytest.approx(.5, abs=1e-15)
    for t, total in [(1, 1), (0, steps), (steps+1, steps)]:
        with pytest.raises(ValueError):
            fs._cosine_m2(t, total)


@pytest.mark.parametrize('scale', [.125, 8.])
def test_cosine_m2_both_caps_and_shadow(scale, monkeypatch):
    from types import SimpleNamespace
    actor = torch.nn.Linear(2, 1, bias=False, dtype=torch.float64)
    d, r = torch.tensor([[1., 0.], [-1., 2.]], dtype=torch.float64)
    terms = []
    def replay(model, batch, *, term, **kwargs):
        terms.append(term)
        return model.weight[0] @ (d if term == 'direct' else r)
    monkeypatch.setattr(fs, 'replay', replay)
    counts = dict(world_size=1, global_responses=1)
    protocol = replace(P, prompts=1, repeats=1)
    shadow = 1.
    for step, z in enumerate((1., .5, 0.), 1):
        actor.zero_grad(set_to_none=True)
        info = fs._aligned_replay(actor, [SimpleNamespace(layouts=[None])], 0., counts, None, scale, .7,
                                  1, False, protocol, schedule='cosine_m2', step=step, steps=3,
                                  m3_shadow_z=shadow)
        assert info['full_abc'] == [1., 5., -1.] and info['grad_scope'] == 'full'
        assert info['schedule_mode'] == 'cosine_m2' and info['schedule_z'] == z and info['schedule_rho'] == .7*z
        assert info['eff_lambda'] == pytest.approx(z*min(scale, .7/math.sqrt(5)))
        assert info['m3_shadow_z'] == shadow
        shadow = .5**(1+1/math.sqrt(5)) if step == 1 else 0.
        assert info['m3_shadow_z_next'] == pytest.approx(shadow)
        if step == 1:
            delta = actor.weight.grad[0]-d
        torch.testing.assert_close(actor.weight.grad[0]-d, z*delta, atol=1e-15, rtol=0.)
    assert terms == ['direct', 'relation']*3


def test_cosine_m2_full_batch_adamw_direct_and_tied_root(tiny_alignment):
    from w2s.latent_opd.objective import KLController
    args, batches, protocol = tiny_alignment
    actor = args[0]
    assert actor.model.embed_tokens.weight is actor.lm_head.weight
    direct = deepcopy(actor)
    oracle, opt = fs.optimizer_for(direct), fs.optimizer_for(actor)
    scored = [fs.score_batch(*args, batch, protocol=protocol, selection='fixed') for batch in batches]
    alpha = KLController().before_step([b.direct.coefficients for b in scored])
    for batch in scored:
        fs.replay(direct, batch, alpha=alpha, global_tokens=48, global_responses=8, term='direct').backward()
    norm = torch.stack([p.grad.norm(dtype=torch.float64).square() for p in direct.parameters()]).sum().sqrt().item()
    root_a = sum(p.grad.flatten().dot(p.grad.flatten()).item() for name, p in direct.named_parameters()
                 if not name.startswith('model.layers.'))
    for p in direct.parameters():
        p.grad.mul_(min(1., 1/(norm+1e-6)))
    oracle.step()
    packed = []
    def total(x):
        if x.numel() == 12:
            packed.append(x)
        return x
    info = fs.train_step(*args, batches, opt, KLController(), protocol=protocol, scale=86.91, selection='fixed',
                         step=50, steps=50, dynamic_align_schedule='cosine_m2', dynamic_align_probe_q=protocol.prompts,
                         dynamic_align_rho=.7, dynamic_align_anchor_steps=(), dynamic_align_band_telemetry=True,
                         reduce_sum=total, m3_shadow_z=0.)
    assert info['eff_lambda'] == 0. and info['gamma'] == 1. and info['grad_norm'] == norm
    assert info['schedule_z'] == info['schedule_rho'] == info['m3_shadow_z'] == 0.
    assert info['grad_scope'] == 'full' and 'probe_abc' not in info and info['full_abc'][1] > 0
    assert len(packed) == 1 and packed[0].dtype == torch.float64
    bands = info['band_telemetry']
    assert [sum(b[k] for b in bands.values()) for k in 'ABC'] == info['full_abc']
    assert bands['root']['A'] == pytest.approx(root_a, rel=1e-12)
    assert bands['root']['R'] == 0. and bands['root']['K'] == 1.
    assert bands['deep']['cos'] is bands['deep']['R'] is bands['deep']['K'] is None
    for a, b in zip(actor.parameters(), direct.parameters(), strict=True):
        assert torch.equal(a.grad, b.grad) and torch.equal(a, b)
        assert all(torch.equal(v, oracle.state[b][k]) for k, v in opt.state[a].items())


def test_alignment_band_boundaries_and_shard_sum(monkeypatch):
    from types import SimpleNamespace
    actor = torch.nn.Module()
    actor.model = torch.nn.Module()
    actor.model.layers = torch.nn.ModuleList(torch.nn.Linear(1, 1, bias=False) for _ in range(36))
    actor.model.norm = torch.nn.Linear(1, 1, bias=False)
    params = list(actor.parameters())
    d = torch.arange(1, len(params)+1, dtype=torch.float64)
    r = -torch.flip(d, (0,))
    def replay(model, batch, *, term, **kwargs):
        weights = torch.cat([p.flatten() for p in params])
        return weights.double() @ (d if term == 'direct' else r)
    monkeypatch.setattr(fs, 'replay', replay)
    expected = torch.stack([_abc(d[i:i+12], r[i:i+12]) for i in range(0, len(params), 12)])
    calls = []
    def total(x):
        calls.append(x)
        assert torch.equal(x, expected)
        return x+expected.flip(0)
    info = fs._aligned_replay(actor, [SimpleNamespace(layouts=[None])], 0., dict(world_size=2, global_responses=2),
                              total, 1., .7, 2, False, replace(P, repeats=1), params=params, band_telemetry=True)
    assert len(calls) == 1 and info['full_abc'] == (2*_abc(d, r)).tolist()
    for name, (a, b, c) in zip(('shallow', 'middle', 'deep', 'root'), (expected+expected.flip(0)).tolist()):
        assert info['band_telemetry'][name] == pytest.approx(dict(A=a, B=b, C=c, cos=c/math.sqrt(a*b),
            R=info['eff_lambda']*math.sqrt(b/a), K=info['gamma']+info['eff_lambda']*c/a))


@pytest.fixture
def v3_run(tmp_path):
    root, _ = document(tmp_path)
    publish_file(root/'inputs/order0.json', [dict(id=str(i), text=f'Compute {i} plus eight?') for i in range(200)])
    publish_file(root/'inputs/split.json', dict(split_id='fixture'))
    publish_file(root/'cal4.json', [])
    publish_file(root/'plan4.json', dict(plan=[[1.]], calibration_id=fingerprint('calibration', [])))
    publish_file(root/'scale4.json', dict(lambda_1to1=86.91))
    for key in ('plan4', 'scale4'):
        rd.receipt(root, key, [root/(key+'.json')])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(747)
        raw = student.tiny_qwen('qwen3', vocab_size=260, layers=1)
        teachers = [fs.wrap_model(student.tiny_qwen('qwen2', vocab_size=260, layers=1).eval().requires_grad_(False))
                    for _ in range(2)]
        models = workers.Models(fs.wrap_model(raw), fs.wrap_model(student.clone_frozen_reference(raw)),
                                *teachers, tiny(), tiny(True))
        kw = dict(protocol=replace(P, dynamic_ot_steps=(300,)), steps=3, save_every=1, code_sha='fixture',
                  scratch=root/'scratch', model_id={'qwen4': 'rev'}, selection='fixed', dynamic_align_rho=.7,
                  dynamic_align_probe_q=P.prompts, dynamic_align_anchor_steps=(), dynamic_align_schedule='cosine_m2',
                  dynamic_align_band_telemetry=True, rollout=lambda s, v, w, g: fake_answer(w))
        yield root, models, kw


def test_cosine_m2_resume_absolute_step_and_shadow(v3_run):
    root, models, kw = v3_run
    def interrupt(step):
        assert step == 1
        raise InterruptedError
    with pytest.raises(InterruptedError):
        workers.train(root, 'L0', models, after_commit=interrupt, **kw)
    first = read_json(root/'L0/steps/1.json')
    assert first['schedule_z'] == first['m3_shadow_z'] == 1.
    assert first['m3_shadow_z_next'] == .5**(1+max(0., -first['grad_cos']))
    for change in (dict(dynamic_align_schedule=None), dict(export_steps=(2, 3)), dict(steps=4)):
        with pytest.raises(ValueError, match='foreign run'):
            workers.train(root, 'L0', models, **(kw | change))
    assert workers.train(root, 'L0', models, **kw)
    second = read_json(root/'L0/steps/2.json')
    assert second['schedule_z'] == .5 and second['m3_shadow_z'] == first['m3_shadow_z_next']
    assert second['grad_scope'] == 'full' and 'full_abc' in second and 'band_telemetry' in second
    last = read_json(root/'L0/steps/3.json')
    assert last['schedule_z'] == last['m3_shadow_z'] == last['eff_lambda'] == 0. and last['gamma'] == 1.


@pytest.mark.parametrize('save', [False, True])
def test_worker_custom_export_and_checkpoint_retention(v3_run, monkeypatch, save):
    root, models, kw = v3_run
    # Mock computation and transient rollouts only. Exercise actual publishes, receipts, commits and rotations.
    publish = pe.publish
    def snapshot(path, *args, **kwargs):
        if path.parent == root/'exports':
            publish(path, *args, **kwargs)
    monkeypatch.setattr(pe, 'publish', snapshot)
    monkeypatch.setattr(pe, 'retire_transient', lambda *args: None)
    monkeypatch.setattr(workers, 'estimate', lambda *args, **kwargs: None)  # sub-tick mock steps
    def fake_step(actor, ref, plus, base, s, t, batches, opt, controller, **options):
        if save and not opt.state:
            for p in actor.parameters():
                p.grad = torch.zeros_like(p)
            opt.step()
        return dict(global_tokens=1)
    monkeypatch.setattr(fs, 'train_step', fake_step)
    kw.update(steps=100, save_every=51, export_steps=(40, 100), keep_checkpoint_steps=(40,),
              dynamic_align_schedule=None, dynamic_align_band_telemetry=False, save_checkpoints=save)
    assert workers.train(root, 'L0', models, **kw)
    assert rd.EXPORTS == (100, 160, 200, 300)
    assert {p.name for p in (root/'exports').iterdir()} == {'L0@40', 'L0@100'}
    assert all(rd.verified(root, key) for key in ('L0', 'L0@40', 'L0@100'))
    path = root/'L0/checkpoints'
    if save:
        assert {p.name for p in path.glob('gen-*')} == {'gen-40', 'gen-100'}
        run = read_json(path/'latest.json')['run']
        retained = workers.cp.read_rank(path, run, generation=40)
        assert retained['shared']['progress']['step'] == 40
        assert retained['params'] and read_json(path/'latest.json')['generation'] == 100
    else:
        assert not path.exists()


def test_worker_v3_invalid_configuration_no_rollout(v3_run):
    root, models, kw = v3_run
    for bad in (dict(dynamic_align_schedule='linear'), dict(dynamic_align_rho=None), dict(steps=1),
                dict(dynamic_align_band_telemetry='false'), dict(export_steps=[0, 1]),
                dict(keep_checkpoint_steps=[True]), dict(export_steps='40')):
        with pytest.raises(ValueError):
            workers.train(root, 'L0', models, **(kw | bad))
    assert not (root/'L0').exists() and not kw['scratch'].exists()


def test_custom_early_eval_step_pure_eval_recovery_and_completion(tmp_path):
    root, doc = inputs(tmp_path)
    doc['runtime'].update(sharded_early_eval=2, early_eval_step=40)
    publish_file(root/'frozen.json', doc)
    for key in ('cal4', 'plan4', 'scale4'):
        f = root/(key+'.json')
        publish_file(f, {})
        rd.receipt(root, key, [f])
    for key in ('D0', 'L0', 'S0.4.eval'):
        publish_file(root/'failures'/(key+'.json'), dict(task=key, retry=False))
    # Wrong step inside manifest.json must be rejected by _milestones verification.
    export = root/'exports/L0@40/manifest.json'
    publish_file(export, dict(identity=dict(arm='L0', step=100), tensors=[]))
    rd.receipt(root, 'L0@40', [export])
    with leases.try_lock(root/'supervisor.lock') as lock:
        with pytest.raises(ValueError, match='wrong exported policy'):
            sup.Supervisor(doc, CARDS[:2], Observer(), lock, spawn=Process, resume=True)
    # Authentic step=40 export passes verification, schedules ONLY L0.early.0/1 with weights='L0@40'.
    publish_file(export, dict(identity=dict(arm='L0', step=40), tensors=[]))
    rd.receipt(root, 'L0@40', [export])
    for key in rd.EARLY_SHARDS:
        m = rd.eval_manifest(root, key, P)
        assert m.weights == 'L0@40' and len(m.blocks) == 18
    obs = Observer()
    obs.available = 0
    with leases.try_lock(root/'supervisor.lock') as lock:
        q = sup.Supervisor(doc, CARDS[:2], obs, lock, spawn=Process, resume=True)
        assert 'L0@40' in q.done and {'D0', 'L0', 'S0.4.eval'} <= q.failed
        st = q.tick()
        assert st['status'] == 'WAITING'
        assert st['reasons']['L0.early.0'] == ['GPU_COUNT'] and st['reasons']['L0.early.1'] == ['GPU_COUNT']
        assert not any(v == ['GPU_COUNT'] for k, v in st['reasons'].items() if k not in rd.EARLY_SHARDS)
        obs.available = 2
        st = q.tick()
        assert set(st['active']) == set(rd.EARLY_SHARDS)
        for key in rd.EARLY_SHARDS:
            complete(q, key)
        for _ in range(4):
            st = q.tick()
        assert st['status'] == 'BLOCKED' and set(rd.EARLY_SHARDS) <= q.done
    with pytest.raises(ValueError):
        rd.early_eval_step({'early_eval_step': 0})
    with pytest.raises(ValueError):
        rd.early_eval_step({'early_eval_step': True})
