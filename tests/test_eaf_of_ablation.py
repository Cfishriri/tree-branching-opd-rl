from contextlib import contextmanager
from dataclasses import replace
import json
from threading import get_ident
from types import SimpleNamespace

import pytest
import torch

from scripts import gpu3_eaf_of_ablation as runner
from w2s.adopd_v6 import eaf_wave1, eaf_wave2, student
from w2s.musique_frontier_pi.data import dump, read
from w2s.unified_disagreement_opd.train import Lane


class Tokenizer:
    pieces = ['', 'Action: ', 'look', 'open', 'go', 'Think.\n']
    eos_token_id = 0
    all_special_ids = [0]

    def encode(self, text, **kwargs):
        return [1, self.pieces.index(text.removeprefix('Action: '))]

    def decode(self, ids, **kwargs):
        return ''.join(self.pieces[i] for i in ids)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('base_logits', torch.tensor([[0., 0., 0., 1.4, -.2, 0.]]))
        self.adapter = torch.nn.Parameter(torch.tensor([[0., 0., .2, -.5, .5, 0.]]))
        self.disabled = False
        self.owner = get_ident()
        self.proposal_inputs = []

    @contextmanager
    def disable_adapter(self):
        assert get_ident() == self.owner and torch.is_inference_mode_enabled() and not self.training
        assert not self.disabled
        self.disabled = True
        try:
            yield
        finally:
            self.disabled = False

    def backbone(self, input_ids, *, use_cache, output_hidden_states, output_attentions):
        assert self.disabled and not any((use_cache, output_hidden_states, output_attentions))
        self.proposal_inputs.append(input_ids.tolist()[0])
        # Earlier positions differ so an accidental first-position projection fails.
        h = torch.zeros((*input_ids.shape, 1))
        h[:, -1] = 1.
        return SimpleNamespace(last_hidden_state=h)

    def forward(self, hidden):
        assert hidden.shape == (1, 1) and hidden.item() == 1.
        return hidden @ (self.base_logits if self.disabled else self.base_logits + self.adapter)


def tiny_policy():
    model = TinyModel()
    def hidden(prompt, raw, rows):
        assert model.disabled and prompt == [1, 4]
        return torch.ones(len(rows), 1)
    return SimpleNamespace(model=model, base=SimpleNamespace(model=model.backbone), tokenizer=Tokenizer(),
                           eos={0}, weight=model.base_logits, temperature=.8, project=model, hidden=hidden,
                           hidden_batch=lambda turns: [torch.ones(len(t.rows), 1) for t in turns])


@pytest.mark.parametrize('training', [False, True])
def test_frozen_proposer_last_position_and_restore(training, monkeypatch):
    p = tiny_policy()
    p.model.train(training)
    propose = eaf_wave2.local_frozen_self_proposer(p).propose_action
    args = dict(prompt=[1, 4], thought_prefix=[5], legal_commands=['LOOK', 'go', 'open'], excluded_command='look')
    result = propose(7, 0, **args)
    assert result == dict(no_deviation=False, command='open', raw_ids=[1, 3, 0], action_rows=[1], teacher_gen_tokens=3)
    assert p.model.proposal_inputs == [[1, 4, 5], [1, 4, 5, 1], [1, 4, 5, 1, 3]]
    assert propose(7, 0, **dict(args, thought_prefix=[5]*94))['no_deviation']
    assert p.model.training == training and not p.model.disabled
    def fail(*args):
        raise ValueError('projection failed')
    monkeypatch.setattr(p, 'project', fail)
    with pytest.raises(ValueError, match='projection failed'):
        propose(7, 0, **args)
    assert p.model.training == training and not p.model.disabled


def test_of_local_forest_intervention_and_real_update(tmp_path, monkeypatch):
    p = tiny_policy()
    previous_adapter = p.model.adapter.detach().clone()
    role = runner.ROLE
    out = tmp_path / role
    out.mkdir()
    dump(tmp_path / 'lr_decision.json', dict(selected_lr='1e-4', n_match=128))
    dump(tmp_path / 'probe_64.json', list(range(64)))
    forbidden = lambda *a, **kw: pytest.fail('Remote IPC or background thread in OF_s0')
    monkeypatch.setattr(eaf_wave2, 'ThreadPoolExecutor', forbidden)
    monkeypatch.setattr(student, 'remote_teacher', forbidden)
    monkeypatch.setattr(student, 'Client', forbidden)
    probes, evaluations = [], []
    monkeypatch.setattr(eaf_wave1, 'probe_metrics', lambda *a, **kw: probes.append(kw['scheduled_update']))
    monkeypatch.setattr(eaf_wave1, 'evaluate', lambda *a, **kw: evaluations.append(kw))

    def forests(run, policy, bench, tasks, start, budget, query, *, privileged, seed, max_turns, intervene):
        assert privileged and seed == 20261207 and max_turns == 35 and len(tasks) == 8
        groups = []
        for n in range(start, start + 8):
            legal = ['look'] if n % 8 == 7 else ['look', 'go', 'open']
            state = SimpleNamespace(done=False, legal=legal, reward=0.)
            turn = student.Turn([1], [1, 4], [5, 1, 2, 0], [-2.]*4, (2,), True, 'look', state, n, 0, 0, False, True)
            assert len(list(query(turn, .8))) == 1
            leaves = []
            for i in range(4):
                game = SimpleNamespace(step=lambda command: state)
                lane = Lane(game, state, state, None, False, max_turns=35)
                lane.forest, lane.leaf = n, i
                if i < 2:
                    lane.turns.append(replace(turn, identifier=i*50))
                leaves.append(lane)
            intervene(leaves[0], leaves[1:], 0)
            deviated = len(legal) > 1
            for i, leaf in enumerate(leaves):
                if i >= 2:
                    if deviated:
                        assert leaf.turns[0].is_teacher_intervention and leaf.turns[0].command == 'open'
                    leaf.turns.append(replace(turn, identifier=i*50+int(deviated), raw=[1, 3 if i == 2 else 4, 0],
                                              rows=(1,), old=[-2.]*3))
                leaf.current = SimpleNamespace(done=True, reward=float(i == 2 and n % 8 in (0, 7)))
            groups.append((0, [], leaves, [], None))
        return groups

    real_optimize = student.optimize
    seen_credit = []
    def optimize(policy, query, inputs, named, optimizer, previous, *, credit):
        assert get_ident() == p.model.owner
        logp = ((p.model.base_logits + p.model.adapter.detach()) / .8).log_softmax(-1)
        q = (p.model.base_logits / .8).log_softmax(-1)
        reverse, forward = (logp.exp()*(logp-q)).sum().item(), (q.exp()*(q-logp)).sum().item()
        expected = 0.
        for turns, rewards in inputs:
            for t, leaf, shared in turns:
                advantage, boost = credit[id(t)]
                if t.is_teacher_intervention:
                    assert shared and leaf == 2 and advantage == 0 and not t.old
                if t.forest % 8 == 0:
                    assert boost == (.25 if (leaf,t.identifier) in ((0,0),(2,100)) else 0.)
                    assert advantage == {101:.5, 151:-.5}.get(t.identifier, 0.)
                    seen_credit.append(t.identifier)
                expected += (forward if t.is_teacher_intervention else reverse) * (1/len(turns) + boost) / len(inputs)
        step = real_optimize(policy, query, inputs, named, optimizer, previous, credit=credit)
        assert step['opd_loss'] == pytest.approx(expected, abs=1e-6)
        return step
    monkeypatch.setattr(student, 'forests', forests)
    monkeypatch.setattr(student, 'optimize', optimize)
    eaf_wave2.train(tmp_path, p, SimpleNamespace(train=list(range(8))), {}, role, dict(seeds=[20261207], contract={}))
    updates = [json.loads(line) for line in (out/'updates.jsonl').read_text().splitlines()]
    assert len(updates) == 32 and all(r['delivered'] and r['g_D'] > 0 for r in updates)
    assert any(r['g_R'] > 0 for r in updates) and not torch.equal(previous_adapter, p.model.adapter)
    assert seen_credit and probes == list(range(0,33,4)) and (out/'latest_checkpoint.pt').is_file()
    assert evaluations == [dict(label='OF_s0@128', observed_forests=128)]
    assert updates[1]['forest_metrics'][-1]['no_deviation'] and updates[1]['forest_metrics'][-1]['teacher_tokens'] == 0
    assert read(out/'complete.json') == dict(forests=128, qualifying=112, rescued=16,
                                            conversion_rate=16/112, warning='low_rescue_conversion')


def test_privileged_prompt_required_before_proposing():
    turn = SimpleNamespace(has_facts=True, privileged=[1], blind=[1])
    with pytest.raises(ValueError, match='privileged'):
        eaf_wave2.splice(None, None, SimpleNamespace(turns=[turn]), [], 0)


def test_gpu3_admission_title_and_paired_results(tmp_path, monkeypatch):
    from test_eaf_wave1 import eval_fixture
    single = runner.single_card
    options = {}
    monkeypatch.setattr(single, 'main', lambda **kwargs: options.update(kwargs))
    runner.main()
    assert options['name'] == 'eaf_of_gpu3_20261212_r01' and options['entry'] == runner.ENTRY
    role, title, gpus = (options[k] for k in ('role','title','gpus'))
    assert role == 'OF_s0' and title == 'OF_s0_end_18_30' and len(title.encode()) == 15
    assert single.parse_args([], role=role, gpus=gpus).student_gpu == 3
    for other in (0, 1, 2):
        with pytest.raises(SystemExit):
            single.parse_args(['--student-gpu', str(other)], role=role, gpus=gpus)
    run = tmp_path/'runs'/options['name']
    run.mkdir(parents=True)
    eval_fixture(run/'gpu1_base', '0k')
    events = []
    @contextmanager
    def acquire(nv, devices):
        assert devices == (3,)
        events.append('lock')
        yield {3: ('GPU-three', 9)}
        events.append('unlock')
    def launch(selected_run, tmp, entry, launched_role, argv0, uuid, fd):
        assert (selected_run, entry, launched_role, argv0, uuid, fd) == (run, runner.ENTRY, role, title, 'GPU-three', 9)
        single.worker(None, {}, run=run, role=role, gpus=gpus, title=title)
        polls = iter((None, 0, 0))
        return SimpleNamespace(pid=123, poll=lambda: next(polls), wait=lambda: 0)
    def train(where, selected_role, cfg):
        out = where/selected_role
        eval_fixture(out, 'OF_s0@128', 128)
        (out/'latest_checkpoint.pt').touch()
        dump(out/'complete.json', dict(forests=128))
    def snapshot(nv, gpu):
        assert gpu == 3 and events[-1] != 'unlock'
        return dict(uuid='GPU-three', pids=[123])
    monkeypatch.setattr(single, 'acquire', acquire)
    monkeypatch.setattr(single, 'verify_worker', lambda run, nv, gpu: events.append(gpu))
    monkeypatch.setattr(single, 'process_title', lambda short, full: events.append((short,full)))
    monkeypatch.setattr(single, 'snapshot', snapshot)
    monkeypatch.setattr(single, 'train_student', train)
    monkeypatch.setattr(single, 'launch_worker', launch)
    monkeypatch.setattr(single, 'frozen', lambda *a: None)
    monkeypatch.setattr(single, 'FROZEN', ())
    single.supervise(None, {}, 3, run=run, tmp=tmp_path/'tmp', role=role, gpus=gpus, title=title, entry=runner.ENTRY)
    assert events == ['lock', 3, (title,title), 'unlock']
    status = read(run/'status.json')
    assert status['phase'] == 'completed' and status['versus_0k']['count'] == 274 and not status['retry']
    assert status['versus_0k']['p_value'] == 1 and status['versus_0k']['splits']['valid_unseen']['count'] == 134
