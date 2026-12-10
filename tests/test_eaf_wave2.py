from types import SimpleNamespace

import torch

from w2s.adopd_v6 import eaf_wave2


class ToyTokenizer:
    def encode(self, text, add_special_tokens=False):
        return [ord(char) for char in text]


def test_constrained_actions_are_legal_and_deviate():
    tokenizer = ToyTokenizer()
    trie, candidates = eaf_wave2.candidate_trie(tokenizer, ['look', 'open door'], 'LOOK', 0)
    assert candidates == ['open door']
    command, ids = eaf_wave2.constrained_greedy(lambda _: [0] * 128, trie)
    assert command in candidates and command.casefold() != 'look'
    assert ids[-1] == 0
    trie, candidates = eaf_wave2.candidate_trie(tokenizer, ['look'], 'look', 0)
    assert trie == {} and candidates is None


def test_intervention_rl_mask_and_assertion():
    turn = SimpleNamespace(is_teacher_intervention=True)
    assert eaf_wave2.intervention_rl_mask(turn) == 0
    try:
        eaf_wave2.assert_rl_eligible(turn)
    except AssertionError:
        pass
    else:
        raise AssertionError('teacher intervention entered RL loss')


def test_branch_baselines_forward_kl_and_conversion():
    blind, intervention, delta = eaf_wave2.branch_advantages([0, 0, 1, 1])
    assert blind == [0, 0, 0, 0]
    assert intervention == [0, 0, 0, 0]
    assert delta == 1
    blind, intervention, delta = eaf_wave2.branch_advantages([0, 1, 0, 1])
    assert blind[1] == .5 and intervention[3] == .5 and delta == 0
    q = torch.log_softmax(torch.tensor([[0.0, 1.0]]), -1)
    logp = torch.log_softmax(torch.tensor([[1.0, 0.0]]), -1)
    loss, weight = eaf_wave2.intervention_objective(logp, q, delta=1.5)
    assert loss.shape == (1,) and weight == 1.5
    assert eaf_wave2.conversion_counts([0, 0, 1, 0]) == (1, 1)
    assert eaf_wave2.conversion_rate(2, 1) == .5


def test_wave2_gpu_allowlist_and_chain():
    eaf_wave2.validate_gpu_plan({0, 2})
    assert eaf_wave2.WAVE2_CHAIN == ('A_s0', 'F_s0', 'A_s1', 'F_s1')
    try:
        eaf_wave2.validate_gpu_plan({0, 1, 2})
    except ValueError:
        pass
    else:
        raise AssertionError('GPU 1 was allowed')


def test_eaf_static_global_names_and_stdlib_members():
    import ast
    import builtins
    from pathlib import Path
    import symtable
    import time
    import tempfile
    import shutil
    roots = Path(__file__).resolve().parents[1]
    paths = [*roots.glob('scripts/*eaf*.py'), *roots.glob('w2s/adopd_v6/eaf*.py'),
             *(roots / 'w2s/adopd_v6' / f'{name}.py' for name in
               ('optimization', 'student', 'teacher', 'ipc', 'action', 'model', 'benchmarks')),
             roots / 'w2s/unified_disagreement_opd/train.py']
    errors = []
    modules = dict(time=time, tempfile=tempfile, shutil=shutil)
    def inspect(table, allowed, path):
        for sym in table.get_symbols():
            if sym.is_referenced() and sym.is_global() and sym.get_name() not in allowed:
                errors.append(f'{path.name}:{table.get_name()}: {sym.get_name()}')
        for child in table.get_children():
            inspect(child, allowed, path)
    for path in paths:
        source = path.read_text(encoding='utf-8')
        tree = ast.parse(source)
        root = symtable.symtable(source, str(path), 'exec')
        defined = {s.get_name() for s in root.get_symbols() if s.is_assigned() or s.is_imported()}
        inspect(root, defined | set(dir(builtins)) | {'__file__', '__name__', '__package__'}, path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in modules:
                if not hasattr(modules[node.value.id], node.attr):
                    errors.append(f'{path.name}:{node.lineno}: {node.value.id}.{node.attr}')
    assert not errors, errors


def test_splice_legal_action_and_off_policy_credit():
    from w2s.adopd_v6.student import Turn
    from w2s.unified_disagreement_opd.train import Lane
    class Tokenizer(ToyTokenizer):
        all_special_ids = [0]
        def decode(self, ids, **kwargs):
            return ''.join(chr(i) for i in ids if i)
    tok = Tokenizer()
    state = SimpleNamespace(legal=['look', 'open door'], done=False, reward=0.)
    def lane(leaf):
        game = SimpleNamespace(step=lambda cmd: SimpleNamespace(legal=[], done=True, reward=float(leaf == 2)))
        obj = Lane(game, state, state, None, False, max_turns=35)
        obj.leaf = leaf
        obj.forest = 12
        return obj
    leaves = [lane(i) for i in range(4)]
    raw = tok.encode('Think.\nAction: look') + [0]
    turn = Turn([1], [1,2], raw, [0]*len(raw), tuple(range(15,19)), True, 'look', state, 12, 0, 0, False)
    leaves[0].turns.append(turn)
    used = []
    def propose(forest, fork, **kwargs):
        assert kwargs['thought_prefix'] == tok.encode('Think.\n') and kwargs['prompt'] == [1,2]
        assert kwargs['excluded_command'] == 'look'
        used.append(True)
        ids = tok.encode('Action: open door') + [0]
        return dict(no_deviation=False, raw_ids=ids, command='open door',
                    action_rows=[i for i in range(8,17) if ids[i] != 32])
    policy = SimpleNamespace(tokenizer=tok, eos={0})
    eaf_wave2.splice(policy, SimpleNamespace(propose_action=propose), leaves[0], leaves[1:], 0)
    assert used == [True] and all(x.turns[0].is_teacher_intervention for x in leaves[2:])
    for i in (0,1):
        leaves[i].current = SimpleNamespace(done=True, reward=0.)
    leaves[1].turns = [turn.__class__(**vars(turn))]
    args, credit, row = eaf_wave2.forest_input((0, [], leaves, [], None), 'F')
    assert row['qualifying'] == row['rescued'] == 1 and row['delta'] == .5
    assert row['teacher_tokens'] == len(tok.encode('Action: open door'))+1
    assert len(args[0]) == 3 and args[0][-1][2]
    assert credit[id(leaves[2].turns[0])][0] == 0
    n = len(turn.rows) + len(leaves[2].turns[0].rows)
    assert credit[id(turn)][1] == credit[id(leaves[2].turns[0])][1] == .5/n
    leaves[3].turns[0].is_teacher_intervention = False
    import pytest
    with pytest.raises(AssertionError, match='rl_mask'):
        eaf_wave2.forest_input((0,[],leaves,[],None), 'F')


def test_optimizer_uses_boosted_forward_kl_and_rejects_teacher_rl():
    from w2s.adopd_v6.optimization import optimize
    import pytest
    model = torch.nn.Linear(1, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.],[-1.]]))
    student, teacher = (SimpleNamespace(rows=(0,), raw=[1], old=[],
                                        is_teacher_intervention=i) for i in (False, True))
    policy = SimpleNamespace(model=model, temperature=.8, hidden_batch=lambda turns: [torch.ones(1,1)]*len(turns),
                             project=model)
    q = torch.tensor([[0., 1.]]).log_softmax(-1)
    logp = (model(torch.ones(1,1))/.8).log_softmax(-1).detach()
    reverse = (logp.exp()*(logp-q)).sum()
    forward = (q.exp()*(q-logp)).sum()
    data = [([(student,0,False),(teacher,2,True)], [0,0,1,1])]
    opt = torch.optim.AdamW(model.parameters(), lr=.01)
    credit = {id(student):(0,.5), id(teacher):(0,.5)}
    step = optimize(policy, lambda t,temp: [(t.rows,q)], data, list(model.named_parameters()), opt, None, credit=credit)
    assert step['opd_loss'] == pytest.approx(float(reverse+forward)) and step['g_R'] == 0
    assert step['updated'] and step['grpo_rows'] == 1 and step['opd_rows'] == 2 and step['weight'] == 1
    credit[id(teacher)] = (1,0)
    with pytest.raises(AssertionError, match='rl_mask'):
        optimize(policy, None, data, list(model.named_parameters()), opt, None, credit=credit)



def test_wave2_training_calls_real_prefetch_and_update_entry(tmp_path, monkeypatch):
    from w2s.adopd_v6 import eaf_wave1, student
    from w2s.musique_frontier_pi.data import dump, read
    from w2s.unified_disagreement_opd.train import Lane
    import json
    dump(tmp_path / 'wave1_complete.json', dict(completed=True))
    dump(tmp_path / 'lr_decision.json', dict(selected_lr='5e-5', n_match=8, target_forests=400))
    dump(tmp_path / 'probe_64.json', [])
    model = torch.nn.Linear(1, 2, bias=False)
    policy = SimpleNamespace(model=model, temperature=.8, project=model,
        hidden_batch=lambda turns: [torch.ones(1,1)]*len(turns))
    # Align the rewarded action and the teacher so the two toy gradients do not cancel.
    torch.nn.init.zeros_(model.weight)
    class Event:
        def record(self): pass
        def wait(self): pass
    monkeypatch.setattr(torch.cuda, 'Event', Event)
    monkeypatch.setattr(eaf_wave1, 'probe_metrics', lambda *a, **kw: None)
    seen = []
    monkeypatch.setattr(eaf_wave1, 'evaluate', lambda *a, **kw: seen.append(kw['label']))
    def targets(turn, temp):
        yield turn.rows, torch.tensor([[0.,1.]]).log_softmax(-1)
    monkeypatch.setattr(student, 'remote_teacher', lambda *a, **kw: (None, targets))
    def forests(run, policy, bench, tasks, start, budget, teacher, **kwargs):
        assert len(tasks) == 8 and kwargs['max_turns'] == 35
        groups = []
        for f in range(8):
            leaves = []
            for i in range(4):
                turn = student.Turn([1],[1,2],[int(i==2)],[-.69314718],(0,),True,'look',None,f,i*50,0,False)
                state = SimpleNamespace(done=True, reward=float(i==2))
                leaves.append(Lane(None,state,state,None,False,turns=[turn],max_turns=35))
            groups.append((0,[],leaves,[],None))
        return groups
    monkeypatch.setattr(student, 'forests', forests)
    for role in ('A_s0','F_s1'):
        out = tmp_path / role
        out.mkdir()
        eaf_wave2.train(tmp_path, policy, SimpleNamespace(train=list(range(8))), {}, role,
                        dict(seeds=[10,11], contract={}))
        updates = list(map(json.loads, (out/'updates.jsonl').read_text().splitlines()))
        assert [r['cumulative_rollout_tokens'] for r in updates] == [16,32]
        assert all(r['opd_rows'] == 16 and r['delivered'] for r in updates)
        assert read(out/'complete.json')['qualifying'] == (8 if role.startswith('A') else 0)
    assert seen == ['A_s0@8', 'F_s1@8']

