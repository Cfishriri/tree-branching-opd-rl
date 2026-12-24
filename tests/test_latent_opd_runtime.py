"""CPU replay of the actual queue, model, persistence and evaluation paths. No devices."""
from copy import deepcopy
from dataclasses import asdict, replace
import json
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
