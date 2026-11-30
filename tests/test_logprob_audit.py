import io
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model

from w2s.core import Ledger
from w2s.backend import Backend
from w2s.logprob_audit import forced_cached_logps, full_logps, gradient_comparison, guarded_run, summarize
from w2s.rollout import Sample
from w2s.train import tiny_model


@pytest.fixture
def model():
    torch.set_num_threads(2)
    torch.manual_seed(9)
    return tiny_model().eval()


def test_forced_replay_matches_sampling_and_full_sequence(model):
    prefix = [1, 3, 4, 5]
    draws = Backend(model, Ledger(100), [], 7).sample(prefix, 4, 7)
    suffixes = [draw.tokens for draw in draws]
    expected = [torch.tensor(draw.logps) for draw in draws]
    for batch_prefill in [False, True]:
        replay = forced_cached_logps(model, prefix, suffixes, batch_prefill=batch_prefill)
        for actual, old, suffix in zip(replay, expected, suffixes):
            sample = Sample(prefix[:2], prefix[2:] + suffix, 2, [], False)
            torch.testing.assert_close(actual, old, atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(actual, full_logps(model, sample), atol=1e-6, rtol=1e-6)
            torch.testing.assert_close(actual, full_logps(model, sample, keep_all=True), atol=1e-6, rtol=1e-6)


def test_finished_row_dummy_does_not_change_live_rows(model):
    suffixes = [[2], [6, 7, 8, 9], [8, 9], [5, 4, 3]]
    original = forced_cached_logps(model, [1, 3], suffixes)
    changed_dummy = forced_cached_logps(model, [1, 3], suffixes, dummy=1)
    for suffix, row, changed in zip(suffixes, original, changed_dummy):
        torch.testing.assert_close(row, changed, atol=1e-6, rtol=1e-6)
        single = forced_cached_logps(model, [1, 3], [suffix])[0]
        torch.testing.assert_close(row, single, atol=1e-6, rtol=1e-6)


def test_summary_distinguishes_outside_and_active_clipping():
    reference = [torch.zeros(2), torch.zeros(2)]
    actual = [torch.tensor([.3, -.3]), torch.tensor([.3, -.3])]
    result = summarize(actual, reference, [1., 0.])
    assert result['ratio_outside_fraction'] == 1
    assert result['active_clip_fraction'] == .5
    assert result['abs_logp_p50'] == pytest.approx(.3)
    assert result['abs_logp_max'] == pytest.approx(.3)
    with pytest.raises(ValueError, match='alignment'):
        summarize(actual, [torch.zeros(1), torch.zeros(2)], [1., 0.])


def test_gradient_control_has_no_parameter_update(model):
    model = get_peft_model(model, LoraConfig(r=2, lora_alpha=4, target_modules=['q_proj', 'v_proj'],
                                           lora_dropout=0., task_type='CAUSAL_LM'))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    draws = Backend(model, Ledger(100), [], 7).sample([1, 3], 4, 5)
    samples = [Sample([1, 3], d.tokens, 0, d.logps, False) for d in draws]
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    result, _ = gradient_comparison(model, samples, [1., 0., 0., 0.])
    assert result['cached_gradient_norm'] > 0
    assert result['cosine'] == pytest.approx(1., abs=1e-5)
    assert result['relative_l2_difference'] < 1e-5
    assert all(torch.equal(before[n], p) for n, p in model.named_parameters())
    assert all(p.grad is None for p in model.parameters())


def test_entry_rejects_missing_gpu_isolation_before_accessing_outputs(monkeypatch):
    monkeypatch.delenv('CUDA_VISIBLE_DEVICES', raising=False)
    with pytest.raises(RuntimeError, match='UUID isolation'):
        guarded_run(None)


@pytest.mark.parametrize('lock_available', [False, True])
def test_entry_rejects_owned_lock_or_busy_gpu(monkeypatch, lock_available):
    import w2s.logprob_audit as audit
    import w2s.gpu_admission as admission
    root = Path(__file__).resolve().parents[1]
    monkeypatch.setattr(audit, 'PROJECT', root)
    uuid = 'GPU-34c88f6b-c903-1130-23d0-91735daf479c'
    monkeypatch.setenv('CUDA_VISIBLE_DEVICES', uuid)
    monkeypatch.setattr(admission, 'lock_file', lambda path: io.StringIO() if lock_available else None)
    monkeypatch.setattr(admission, 'query_gpus', lambda: [dict(uuid=uuid, index=2, name="NVIDIA A800",
                        used_mib=74513, free_mib=7407, util_percent=80,
                        processes_known=True, processes=[dict(pid=55261)])])
    monkeypatch.setattr(audit, 'run', lambda args: pytest.fail('Busy GPU must not launch'))
    args = SimpleNamespace(output=root / 'runs/unused', snapshot=root / 'runs/snapshot.json',
                           groups=root / 'runs/groups.jsonl')
    with pytest.raises(RuntimeError, match='not idle' if lock_available else 'lock is held'):
        guarded_run(args)
