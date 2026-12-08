import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

import torch


COLAB = Path(__file__).resolve().parents[1] / 'colab'
SCRIPT = COLAB / 'alfworld_disagreement_opd.py'
SPEC = importlib.util.spec_from_file_location('alfworld_disagreement_opd', SCRIPT)
runner = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = runner
SPEC.loader.exec_module(runner)


class PieceTokenizer:
    all_special_ids = [100]

    def __init__(self, *parts):
        self.parts = parts

    def decode(self, ids, skip_special_tokens=True):
        return ''.join(self.parts[i] for i in ids if i not in (99, 100))


def test_action_rows_keep_first_verbs_and_single_word_commands():
    runner.check_mask()
    for verb, rest in ((' go', ' to drawer 1'), (' take', ' a book'),
                       ('look', ''), ('inventory', ''), ('help', '')):
        tok = PieceTokenizer('Thought: ', 'consider', '\nAction:', verb, rest,
                             '\nObservation:', ' cupboard 1', '\nAction: unlock')
        raw = [0, 1, 100, 2, 3, 4, 5, 6, 7, 99]
        text, masks, audit = runner.response_masks(tok, raw, {99}, runner.action_span)
        runner.audit_action_rows(tok, raw, {99}, text, masks)
        assert masks['Action'] == ([4, 5] if rest else [4])
        assert masks['Thought'] == [1]
        assert masks['Full'] == [1, *masks['Action']]
        assert audit['special'] == 2
        assert not set(runner.actor_rows(tok, raw, {99}, text)).intersection({2, 6, 7, 8, 9})
    tok = PieceTokenizer('Thought: ', 'think', '\nAction: go', ' to cabinet 1', '\nObservation: saw')
    _, masks, audit = runner.response_masks(tok, [0, 1, 2, 3, 4, 99], {99}, runner.action_span)
    assert masks['Action'] == [3] and audit['crossing'] == 1


def test_turn_disagreement_uses_only_action_rows_and_argmax_is_stable():
    tok = PieceTokenizer('Thought:', ' consider', '\nAction:', ' look', '\nObservation:', ' saw')
    raw = [0, 1, 2, 3, 4, 5, 99]
    _, masks, _ = runner.response_masks(tok, raw, {99}, runner.action_span)
    p = torch.zeros((len(raw), 3))
    q = p.clone()
    q[3, 0] = 3
    d = runner.turn_disagreement(p, q, masks['Action'])
    changed_student, changed_teacher = p.clone(), q.clone()
    changed_student[1, 2] = 123
    changed_teacher[5, 0] = 456
    assert torch.equal(d, runner.turn_disagreement(changed_student, changed_teacher, masks['Action']))
    assert d[0] > 0 and d[2] > 0
    assert torch.equal(runner.turn_disagreement(q, p, masks['Action'])[2], d[2])
    rows = [dict(turn=6, disagreement=float(d[0])), dict(turn=4, disagreement=float(d[0])),
            dict(turn=0, disagreement=0.0)]
    assert runner.select_turn(rows) == 4
    assert runner.select_turn([]) == 0


def test_all_wrong_gradient_uses_fixed_action_opd_weight():
    tok = PieceTokenizer('Thought:', ' consider', '\nAction:', ' take', ' book', '\nObservation:', ' saw')
    raw = [0, 1, 2, 3, 4, 5, 6, 99]
    text, masks, _ = runner.response_masks(tok, raw, {99}, runner.action_span)
    rows = masks['Action']
    actor_rows = runner.actor_rows(tok, raw, {99}, text)
    # Four independent responses and a default-initialized FP32 low-rank adapter.
    x = torch.arange(1, 1 + 4 * len(raw) * 2, dtype=torch.float32).reshape(4, len(raw), 2) / 64
    lora_a = torch.tensor([[0.6], [-0.4]], requires_grad=True)
    lora_b = torch.zeros((1, 3), dtype=torch.float32, requires_grad=True)
    logits = x @ lora_a @ lora_b
    teacher = torch.zeros_like(logits)
    teacher[:, rows, 1] = 2.0
    teacher.requires_grad_()
    rewards = torch.zeros(4)
    current = (logits[:, actor_rows] / runner.TEMPERATURE).log_softmax(dim=-1)[..., 0]
    grpo = runner.ppo_rows(current, current.detach(), rewards[:, None] - rewards.mean()).mean()
    action_opd = runner.action_kl_sum(logits[:, rows], teacher[:, rows]) / (4 * len(rows))
    raw_grad, opd_grad = torch.autograd.grad(action_opd, (logits, lora_b), retain_graph=True)
    actual, teacher_grad = torch.autograd.grad(grpo + 0.25 * action_opd, (lora_b, teacher), allow_unused=True)
    assert grpo.item() == 0.0 and action_opd.item() > 0
    assert torch.count_nonzero(raw_grad[:, [i for i in range(len(raw)) if i not in rows]]) == 0
    assert actual.dtype == torch.float32 and torch.isfinite(actual).all() and torch.count_nonzero(actual) > 0
    assert torch.equal(actual, 0.25 * opd_grad) and teacher_grad is None


def test_notebooks_embed_the_exact_runner_and_launch_the_requested_arms():
    source = SCRIPT.read_bytes()
    expected_sha = hashlib.sha256(source).hexdigest()
    notebooks = (
        ('Tab1_ALFWorld_Disagreement_OPD_025_GRPO_A100_80G.ipynb', runner.TREATMENT),
        ('Tab2_ALFWorld_Root_GRPO_A100_80G.ipynb', runner.CONTROL),
    )
    for name, arm in notebooks:
        nb = json.loads((COLAB / name).read_bytes())
        cells = [''.join(cell['source']) for cell in nb['cells']]
        assert nb['nbformat'] == 4 and len(cells) == 6
        magic, embedded = cells[2].split('\n', 1)
        assert magic == '%%writefile alfworld_disagreement_opd.py'
        assert hashlib.sha256(embedded.encode()).hexdigest() == expected_sha
        ast.parse(embedded)
        for i, cell in enumerate(cells):
            if i != 2:
                ast.parse(cell)
        launch = ast.parse(cells[4])
        command = next(item.value for item in launch.body
                       if isinstance(item, ast.Assign) and item.targets[0].id == 'command')
        cli = [item.value for item in command.elts if isinstance(item, ast.Constant)]
        assert cli[:2] == ['-u', SCRIPT.name]
        assert dict(zip(cli[2::2], cli[3::2])) == {
            '--arm': arm, '--budget-tokens': '160000', '--opd-weight': '0.25', '--seed': '20261206',
        }
