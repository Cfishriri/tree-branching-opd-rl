"""Targeted r01 checks. All models and scheduling fixtures run on CPU."""
from dataclasses import replace
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from scripts import gpu01_epistemic_vcap_queue as queue
from w2s.epistemic_vcap import experiment as exp, learning, report, tasks


class TinyTokenizer:
    pad_token_id = 0
    all_special_ids = [0]

    def encode(self, text, add_special_tokens):
        return [ord(c) for c in text]

    def apply_chat_template(self, messages, **kwargs):
        # Character-level fixture with a common response prefix.
        return [1+(ord(c) % 126) for c in messages[0]['content']] + [1]


def test_compatible_world_token_identity_and_leak_detection(monkeypatch):
    enc = learning.Encoder(TinyTokenizer())
    cases = tasks.panel('test', 2)
    assert len(enc.batch(cases)) == 5*len(cases)
    original = tasks.Case.history
    monkeypatch.setattr(tasks.Case, 'history', lambda c, w, q: original(c, w, q)+str(w))
    with pytest.raises(ValueError, match='leaked'):
        enc.batch(cases)


def test_partition_payoffs_cost_mirrors_and_splits():
    assert len({frozenset(c.names) for c in tasks.panel('test', exp.TEST)}) == exp.TEST
    names = {s: {frozenset(tasks.family(s, i)[0].names) for i in range(30)} for s in tasks.SPLITS}
    assert all(a.isdisjoint(b) for x, a in names.items() for y, b in names.items() if x != y)
    for i in range(8):
        cases = tasks.family('test', i)
        for v, c in enumerate(cases):
            d, cap, now = tasks.values(c, np.full((2, 2, 2), .5))
            assert max(d) == (1. if v == 6 else .5)
            assert np.allclose(now, .5-np.array(c.costs))
            assert np.allclose(tasks.payoff(c).sum(-1), .5)
            if v < 6:
                assert np.argmax(cap) == v % 2
                assert np.allclose(np.sort(cap), np.array([.5, 1.])-c.costs[0])
                assert (max(cap) > max(d)) == (v < 4)
            else:
                assert np.allclose(cap, max(d)-np.array(c.costs))
            ref = tasks.references(c)
            assert ref['privileged_probe'] == 0 and ref['oracle_planner'] >= max(d)
            if c.tier == 'T1':
                assert ref['single_table'] == ref['oracle_planner']
            else:
                assert ref['single_table'] == ref['direct_best']
        assert cases[0].answers == cases[4].answers and cases[0].costs != cases[4].costs
        assert cases[0].outputs == cases[1].outputs and cases[0].answers != cases[1].answers
    assert tasks.training_batch(1, 1, 16) == tasks.training_batch(1, 1, 16)
    assert tasks.training_batch(2, 1, 16) != tasks.training_batch(1, 1, 16)


def test_targets_match_exact_enumeration_and_no_teacher_query():
    c = replace(tasks.family('dev', 0)[0], costs=(.1, .1))
    logits = torch.zeros(1, 2, 2, 2, requires_grad=True)
    a, post, cap, now = learning.targets([c], logits, 'A', .5)
    b = learning.targets([c], logits, 'B', .5)[0]
    p = learning.targets([c], logits, 'P', .5)[0]
    assert torch.allclose(cap, torch.tensor([[.9, .4]]))
    assert torch.allclose(now, torch.tensor([[.4, .4]]))
    assert a.argmax() < 2 and b.argmax() == 2 and torch.equal(p, torch.tensor([[.5, .5, 0., 0.]]))
    assert not any(t.requires_grad for t in (a, b, p, post, cap, now))
    assert torch.equal(learning.targets([c], logits, 'H', .1)[0], b)
    assert torch.equal(learning.targets([c], logits, 'H', .6)[0], a)
    assert torch.allclose(post[0, 1], torch.full((2, 2), .5))
    assert torch.allclose(learning.targets([c], post*50, 'A', .5)[0], b)


def test_real_qwen3_peft_step_and_mask(tmp_path):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.set_num_threads(2)
    cfg = Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=1024)
    model = learning.adapt(Qwen3ForCausalLM(cfg), 123)
    enc = learning.Encoder(TinyTokenizer())
    cases = tasks.training_batch(9, 1, 2)
    model.eval()
    with torch.no_grad():
        root, post, _ = learning.forward(model, enc, cases)
        assert root.shape == (2, 4) and post.shape == (2, 2, 2, 2)
        for i, c in enumerate(cases):
            for j, ids in enumerate(enc.batch([c])):
                logits = model(input_ids=torch.tensor([ids]), use_cache=False).logits[0, -1]
                legal = [enc.letters[c.order.index(a)] for a in range(4 if j == 0 else 2)]
                actual = root[i] if j == 0 else post[i].reshape(4, 2)[j-1]
                assert torch.allclose(logits[legal], actual, atol=2e-5)
    original = {n: p.clone() for n, p in model.named_parameters() if p.requires_grad}
    opt = exp.optimizer_for(model)
    for arm in 'ABPH':
        outcome = learning.update(model, enc, opt, cases, arm, .35, micro=2)
        assert np.isfinite(outcome['grad_norm']) and outcome['grad_norm'] > 0
    assert any(not torch.equal(original[n], p) for n, p in model.named_parameters() if n in original)
    rows = exp.evaluate(tmp_path, model, enc, cases)
    assert len(rows) == 2 and all(r['net'] <= r['oracle']+1e-7 for r in rows)
    with pytest.raises(ValueError, match='mask'):
        learning.forward(model, enc, [replace(cases[0], order=(0, 0, 1, 2))])
    enc.letters[0] = 128
    with pytest.raises(ValueError, match='outside'):
        learning.forward(model, enc, cases)


def test_atomic_report_clusters_and_floor_warnings(tmp_path):
    cases = tasks.panel('test', 6)
    def predict(c, choose):
        return report.scored(c, np.eye(4)[choose], np.full((2, 2, 2), .5))
    direct = [predict(c, 0) for c in cases]
    query = [predict(c, 2+c.view%2 if c.kind == 'useful' else 0) for c in cases]
    assert report.gate_summary(cases, direct)['warnings']
    report.atomic(tmp_path/'initial.json', direct)
    status = dict(state='DONE', jobs={})
    for name in report.JOBS[0][1:]+report.JOBS[1]:
        status['jobs'][name] = dict(state='DONE')
        rows = query if name[0] == 'B' else direct
        report.atomic(tmp_path/f'{name}.json', dict(rows=rows, stats=report.strata(rows)))
    out = report.report(tmp_path, status)
    assert out['comparisons']['B-A']['all']['n'] == 6
    assert out['comparisons']['B-A']['correct_probe']['delta'] == 1.
    assert out['comparisons']['B-A']['mcnemar_by_seed'][0]['wins'] == 6
    assert out['decision'] == 'REVIEW' and (tmp_path/'report.md').exists()
    assert not list(tmp_path.glob('*.part'))
    status['jobs']['B0']['state'] = 'FAILED'
    assert report.report(tmp_path, status)['decision'] == 'INCOMPLETE'


def test_admission_races_and_priority():
    assert queue.simulate()['state'] == 'DONE'
    assert queue.GPUS == (0, 1)
    assert not queue.idle(dict(pids=[1], used=0))
    assert not queue.idle(dict(pids=[], used=2048*2**20+1))
    assert queue.idle(dict(pids=[], used=2048*2**20))
    with pytest.raises(ValueError):
        queue.snapshot(None, 2)
    released = []
    seq = iter([dict(pids=[], used=0, uuid='GPU-0'), dict(pids=[4], used=0, uuid='GPU-0')])
    assert queue.admit(0, lambda _: next(seq), lambda u: 11, released.append) is None
    assert released == [11]
    seq = iter([dict(pids=[], used=0, uuid='GPU-0'), dict(pids=[], used=0, uuid='GPU-1')])
    with pytest.raises(ValueError, match='UUID'):
        queue.admit(0, lambda _: next(seq), lambda u: 12, released.append)
    assert released == [11, 12]


def test_foreign_warning_only_no_retry_and_no_cross_arm_release():
    children, seen, locks, released = {}, [], [], []
    pids = [[], []]
    def observe(g):
        seen.append(g)
        return dict(used=0, uuid=f'GPU-{g}', pids=pids[g])
    def spawn(job, gpu, uuid, fd):
        assert '_end_' not in queue.title(job)
        item = SimpleNamespace(pid=10+gpu, rc=None)
        item.poll = lambda: item.rc
        children[job] = item
        return item
    q = queue.Queue(observe, spawn, lambda u: locks.append(u) or len(locks), released.append,
                    lambda _: True, 'test')
    pids[0] = [55]
    assert not q.tick() and not children and seen == [0]
    pids[0] = []
    q.tick()
    children['gate'].rc = 0
    q.tick()
    pids[0] = [10, 54]
    q.tick()
    q.tick()
    assert len(q.status['warnings']) == 1 and q.running[0][0] == 'A0' and not released
    children['A0'].rc = 1
    q.tick()
    assert q.status['jobs']['A0']['retry'] is False and 'B1' not in children
    pids[0] = []
    q.tick()
    assert 'B1' in children and locks == ['GPU-0', 'GPU-1'] and not released
    children['B1'].rc = children['B0'].rc = 0
    assert q.tick(stop=True) and released == [1, 2]


def test_budget_depends_only_on_time():
    budget = exp.budget(8, .18, 300)
    assert budget['steps'] == 651 and 9 < budget['estimated_gpu0_hours'] < 9.5
    assert exp.budget(500, 200, 120)['warnings'] == ['budget_clamped']


def test_real_train_curve_atomic_adapter_and_stop(tmp_path, monkeypatch):
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from safetensors.torch import load_file
    torch.set_num_threads(2)
    cfg = Qwen3Config(vocab_size=128, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=8, max_position_embeddings=1024)
    model = learning.adapt(Qwen3ForCausalLM(cfg), 999)
    enc = learning.Encoder(TinyTokenizer())
    for key, value in dict(TRAIN_SIZE=2, MICRO=2, EVAL_SIZE=2, TEST=2, CURVE=1).items():
        monkeypatch.setattr(exp, key, value)
    report.atomic(tmp_path/'budget.json', dict(steps=2))
    report.atomic(tmp_path/'curve0.json', dict(all=dict(net=.5)))
    exp.train(tmp_path, 'H0', model, enc, time.monotonic())
    obj = report.read(tmp_path/'H0.json')
    assert obj['steps'] == 2 and len(obj['rows']) == 16 and len(obj['curve']) == 3
    assert len(load_file(tmp_path/'H0.safetensors')) == 4
    assert np.isfinite(obj['curve_auc']) and not list(tmp_path.glob('*.part'))
    (tmp_path/'STOP').touch()
    with pytest.raises(InterruptedError):
        exp.evaluate(tmp_path, model, enc, tasks.panel('dev', 1))


def test_launcher_title_tmpdir_and_fd(monkeypatch, tmp_path):
    monkeypatch.setattr(queue, 'RUN', tmp_path)
    monkeypatch.setattr(queue, 'TMP', tmp_path/'tmp')
    monkeypatch.setattr(queue.subprocess, 'Popen', lambda args, **kw: (args, kw))
    argv, kw = queue.launch('B2', 1, 'GPU-abc', 27)
    assert argv[0] == 'epistemic_B2' and '_end_' not in argv[0]
    assert kw['pass_fds'] == (27,) and kw['env']['CUDA_VISIBLE_DEVICES'] == 'GPU-abc'
    assert kw['env']['TMPDIR'] == str(tmp_path/'tmp'/'B2') and (tmp_path/'tmp'/'B2').is_dir()
