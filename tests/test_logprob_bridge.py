import copy
import json
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model

from w2s import logprob_bridge as bridge
from w2s.logprob_audit import forced_cached_logps
from w2s.train import tiny_model


@pytest.fixture
def fixture(tmp_path):
    torch.set_num_threads(2)
    torch.manual_seed(9)
    model = get_peft_model(tiny_model(), LoraConfig(
        r=2, lora_alpha=4, target_modules=['q_proj', 'v_proj'],
        lora_dropout=0., task_type='CAUSAL_LM')).eval()
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    features = dict(prompt_tokens=[1, 3], prefix_tokens=[4, 5])
    suffixes = [[2, 3], [5, 6, 7], [8, 9], [4, 2]]
    replay = forced_cached_logps(model, [1, 3, 4, 5], suffixes)
    group = dict(example_id='tiny/0', suffix_tokens=suffixes,
                 cached_logps=[(row + .3).tolist() for row in replay],
                 rewards=[1., 0., 0., 0.], ended=[True] * 4, mixed=1)
    snapshot = dict(strong_model='tiny', entries=[dict(record=dict(
        example_id='tiny/0', features=features))])
    snapshot_path, groups_path = tmp_path/'snapshot.json', tmp_path/'groups.jsonl'
    snapshot_path.write_text(json.dumps(snapshot), encoding='utf-8')
    groups_path.write_text(json.dumps(group)+'\n', encoding='utf-8')
    args = SimpleNamespace(snapshot=snapshot_path, groups=groups_path,
        output=tmp_path/'output', precision='fp32', attention='sdpa', gradient_check=True)
    return model, features, group, args


def test_matched_replay_gradient_preserves_stored_data_and_weights(fixture):
    model, features, group, _ = fixture
    original = copy.deepcopy((features, group))
    weights = {name: p.detach().clone() for name, p in model.named_parameters()}
    result, tensors = bridge.analyze_group(model, features, group, gradient_check=True)
    assert result['comparisons']['full_vs_cached_replay']['abs_logp_max'] < 1e-5
    assert result['comparisons']['cached_replay_vs_stored_behavior']['abs_logp_max'] == pytest.approx(.3, abs=1e-5)
    assert result['gradient']['matched_replay_control']['cosine'] == pytest.approx(1., abs=1e-5)
    assert result['gradient']['matched_replay_control']['relative_l2_difference'] < 1e-5
    assert 'stored_behavior' in result['gradient']
    assert (features, group) == original
    assert all(torch.equal(weights[n], p) for n, p in model.named_parameters())
    assert all(p.grad is None for p in model.parameters())
    assert len(tensors['stored_behavior']) == 4


def test_run_writes_zero_update_manifest_and_never_certifies_training(fixture, monkeypatch):
    model, _, _, args = fixture
    monkeypatch.setattr(bridge, 'load_models', lambda _: (model, None, None, None))
    monkeypatch.setattr(torch.cuda, 'max_memory_allocated', lambda: 0)
    inputs = {p: p.read_bytes() for p in [args.snapshot, args.groups]}
    bridge.run(args)
    status = json.loads((args.output/'status.json').read_text())
    manifest = json.loads((args.output/'manifest.json').read_text())
    assert status['status'] == 'completed' and status['groups'] == 1
    assert status['formal_training_ready'] is False
    assert manifest['formal_training_ready'] is False
    assert manifest['generated_tokens'] == manifest['optimizer_updates'] == 0
    assert manifest['reference_role'] == 'fixed_action_numerical_control_only'
    assert set(manifest['input_sha256']) == {str(args.snapshot), str(args.groups)}
    assert 'logprob_bridge.py' in manifest['source_sha256']
    assert all(p.read_bytes() == content for p, content in inputs.items())
    assert (args.output/'logps.pt').is_file()
    with pytest.raises(FileExistsError):
        bridge.run(args)


def test_run_failure_remains_blocked(fixture, monkeypatch):
    _, _, _, args = fixture
    def fail(_):
        raise RuntimeError('injected load failure')
    monkeypatch.setattr(bridge, 'load_models', fail)
    with pytest.raises(RuntimeError, match='injected'):
        bridge.run(args)
    status = json.loads((args.output/'status.json').read_text())
    assert status['status'] == 'failed'
    assert status['formal_training_ready'] is False
    assert status['generated_tokens'] == status['optimizer_updates'] == 0


def test_malformed_group_fails_before_model_load(fixture, monkeypatch):
    _, _, group, args = fixture
    group['cached_logps'][0] = []
    args.groups.write_text(json.dumps(group)+'\n', encoding='utf-8')
    monkeypatch.setattr(bridge, 'load_models', lambda _: pytest.fail('must validate first'))
    with pytest.raises(ValueError, match='alignment'):
        bridge.run(args)


def test_missing_gpu_isolation_rejected_before_output(fixture, monkeypatch):
    _, _, _, args = fixture
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    with pytest.raises(RuntimeError, match='UUID isolation'):
        bridge.guarded_run(args)
    assert not args.output.exists()
