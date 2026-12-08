from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from torch.utils.checkpoint import checkpoint
from transformers import Qwen2Config, Qwen2ForCausalLM

from w2s.adopd_v6 import student


@pytest.fixture
def policy(monkeypatch):
    torch.manual_seed(7)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2))
    model.requires_grad_(False)
    policy = student.Student.__new__(student.Student)
    policy.base = model
    policy.model = get_peft_model(model, LoraConfig(task_type='CAUSAL_LM', r=2,
        target_modules=['q_proj', 'v_proj']))
    policy.weight = model.get_output_embeddings().weight.detach().float()
    policy.pad = 0
    policy.name, policy.system = 'alfworld', 'act'
    tensor = torch.tensor

    def cpu_tensor(*args, **kwargs):
        if kwargs.get('device') == 'cuda':
            kwargs['device'] = 'cpu'
        return tensor(*args, **kwargs)

    monkeypatch.setattr(torch, 'tensor', cpu_tensor)
    return policy


def test_frozen_teacher_survives_lora_update_and_restores_state(policy, monkeypatch):
    monkeypatch.setattr(student, 'ROWS', 2)
    turn = student.Turn([1, 2], [1, 2, 3], [4, 5, 6, 7], [0.] * 4, (0, 1, 3), True,
                        None, None, 0, 0, 0, False, True)
    query = student.local_frozen_self_teacher(policy)
    layer = policy.base.model.layers[0].self_attn.v_proj
    seen = []

    def observe(_module, _input):
        seen.append((layer.disable_adapters, policy.model.training, torch.is_inference_mode_enabled()))

    layer.register_forward_pre_hook(observe)
    policy.model.train()
    generator = query(turn, .8)
    rows, q = next(generator)
    assert seen == [(True, False, True)]
    assert not layer.disable_adapters and policy.model.training
    assert rows == (0, 1) and q.dtype == torch.float32 and not q.requires_grad and not q.is_inference()
    before_teacher = torch.cat([q, next(generator)[1]])
    generator.close()

    def student_logits():
        return policy.project(policy.hidden_batch([turn])[0])

    before_student = student_logits()
    optimizer = torch.optim.SGD((p for p in policy.model.parameters() if p.requires_grad), lr=.5)
    loss = checkpoint(lambda p, target: (p.log_softmax(-1) - target).square().mean(),
                      before_student[:len(rows)], q, use_reentrant=False)
    loss.backward()
    optimizer.step()
    assert not torch.equal(before_student, student_logits())
    assert torch.equal(before_teacher, torch.cat([target for _, target in query(turn, .8)]))

    def bad_projection(_hidden):
        raise RuntimeError('projection failed')

    monkeypatch.setattr(policy, 'project', bad_projection)
    with pytest.raises(RuntimeError, match='projection failed'):
        next(query(turn, .8))
    assert not layer.disable_adapters and policy.model.training
    with pytest.raises(ValueError, match='missing privileged evidence'):
        next(query(replace(turn, privileged=turn.blind), .8))


def test_run_student_uses_privilege_without_ipc_or_health_wait(policy, monkeypatch, tmp_path):
    def unexpected(*args, **kwargs):
        pytest.fail('Unexpected IPC or remote health wait')

    monkeypatch.setattr(student, 'Client', unexpected)
    monkeypatch.setattr(student, 'remote_teacher', unexpected)
    monkeypatch.setattr(student, 'stop', unexpected)
    monkeypatch.setattr(student, 'Student', lambda name, contract: policy)
    policy.tokenizer = SimpleNamespace(apply_chat_template=lambda messages, **kwargs:
                                       [1, 2, 3] if 'hidden fact' in messages[1]['content'] else [1, 2])
    bench = SimpleNamespace(train=[SimpleNamespace(task_id='train')], curve=[], final=[])
    monkeypatch.setattr(student, 'load', lambda *args: bench)
    monkeypatch.setattr(student, 'evaluate', lambda *args: None)
    observed = []
    hidden = policy.hidden

    def record(prompt, raw, rows):
        observed.append(prompt)
        return hidden(prompt, raw, rows)

    monkeypatch.setattr(policy, 'hidden', record)

    def train(run, active_policy, data, output, named, teacher, *, privileged):
        assert active_policy is policy and privileged and output.name == 'adopd_grpo'
        state = SimpleNamespace(observation='room', legal=['look'])
        lane = SimpleNamespace(initial=state, current=state, search=False, turns=[], token_limit=8)
        blind, private, cropped, truncated = policy.contexts(lane, ('hidden fact',))
        assert private != blind
        turn = student.Turn(blind, private, [4], [0.], (0,), True, 'look', state, 0, 0,
                            cropped, truncated, True)
        assert len(list(teacher(turn, .8))) == 1
        assert observed == [private]
        return [data.train[0].task_id]

    monkeypatch.setattr(student, 'train', train)
    student.run_student(tmp_path, tmp_path, 'alfworld', {}, privileged=True, teacher_mode='self_frozen',
                        arms=('adopd_grpo',))
    assert (tmp_path / 'alfworld/complete.json').is_file()
