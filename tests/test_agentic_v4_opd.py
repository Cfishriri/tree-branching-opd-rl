"""Local scientific and fail-closed engineering acceptance for isolated V4."""
from copy import deepcopy
from contextlib import nullcontext
from dataclasses import FrozenInstanceError
import itertools
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from w2s.agentic.data_manifest import TASK_TYPES
from w2s.agentic.env_adapter import AlfworldAdapter, DeterminismError
from w2s.agentic_v4_opd.protocol import (ALL_ARMS, Config, PROTOCOL_VERSION, STAGE1_ARMS,
    atomic_json, build_manifest, digest, file_sha, load_manifest, stage0_subset, train_stream)
from w2s.agentic_v4_opd.causal_memory import (build_causal_summary, student_messages,
    teacher_messages, template_ids, truncate_student_public)
from w2s.agentic_v4_opd.models import (ActionStep, TokenLedger, attach_v4_lora,
    forced_cached_logprobs, greedy_action_step, response_logprobs, sample_action_step, sampled_logprobs,
    stabilize_output_projection, token_action_mask, validate_teacher_compatibility)
from w2s.agentic_v4_opd.opd_loss import (StreamingGradients, action_score, gated_target,
    relative_advantages, reverse_kl, rl_step_loss, selection_distribution)
from w2s.agentic_v4_opd.rollout import collect_forest, replay_prefix
from w2s.agentic_v4_opd.trainer import ForestTrainer, artifact_bytes, save_adapter
from w2s.agentic_v4_opd import trainer as trainer_module
from w2s.agentic_v4_opd import eval_runner
from scripts import agentic_v4_opd_queue as queue


class CharTokenizer:
    eos_token_id = 1
    bos_token_id = 2
    pad_token_id = 0
    all_special_ids = [0, 1, 2]
    chat_template = "local-character-template"
    def encode(self, text, add_special_tokens=False):
        return [ord(c)+3 for c in text]
    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i-3) for i in ids if i >= 3)
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, enable_thinking=False):
        assert enable_thinking is False
        text = "".join(m["role"] + ":" + m["content"] + "\n" for m in messages) + "assistant:"
        return self.encode(text) if tokenize else text
    def get_vocab(self):
        return {str(i): i for i in range(131)}


class TinyTokenizer(CharTokenizer):
    def apply_chat_template(self, messages, tokenize=True, add_generation_prompt=True, enable_thinking=False):
        assert enable_thinking is False
        # A deterministic compact fixture template lets a real CPU Qwen3 exercise
        # actor, teacher, train paths without thousands of CPU attention tokens.
        value = json.dumps(messages, sort_keys=True)
        return [2, 3 + int(digest(value)[:2], 16) % 24, 4, 5]
    def encode(self, text, add_special_tokens=False):
        return [3+ord(c)%28 for c in text]
    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(97+(i-3)%26) for i in ids if i >= 3)
    def get_vocab(self):
        return {str(i): i for i in range(32)}


def public(history=None):
    history = history or []
    return dict(t=len(history)//2, goal="put apple on table", obs="You are at table 1.",
        admissible=["look", "go to fridge 1"], history_messages=history)


def tiny_model(seed=11):
    torch.manual_seed(seed)
    config = Qwen3Config(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=2, num_key_value_heads=1, head_dim=8, max_position_embeddings=8192,
        attention_dropout=0.0, bos_token_id=2, eos_token_id=1, pad_token_id=0,
        tie_word_embeddings=False)
    return Qwen3ForCausalLM(config)


@pytest.fixture(scope="module", autouse=True)
def cpu_threads():
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(old)


def test_config_frozen_latest_dispatch():
    cfg = Config()
    assert cfg.update_batch_tokens == 32768 and cfg.stage1_arm_budget_tokens == 393216
    assert cfg.c_max_tree == 5*50*96 and cfg.c_max_b0 == 4*50*96
    assert STAGE1_ARMS == ("B0", "M2", "M1", "B2", "B1", "B0m")
    assert Config(**json.loads(json.dumps(cfg.to_dict()))) == cfg
    with pytest.raises(ValueError):
        Config(temperature=1)
    with pytest.raises(FrozenInstanceError):
        cfg.L = 1


@pytest.mark.parametrize("future", [dict(future_obs="apple in fridge"), dict(won=True), dict(reward=1),
    dict(sibling="success"), dict(task_id="leak"), dict(env=object()), dict(scene_id="hidden")])
def test_causal_future_invariance_and_api_rejection(future):
    tok = CharTokenizer()
    c_d = public()
    # Arbitrary future modifications outside the API cannot affect its output.
    wrapper = dict(public=c_d, future=future)
    before = build_causal_summary(wrapper["public"], tok)
    wrapper["future"] = dict(other="object moved, terminal failed")
    assert build_causal_summary(wrapper["public"], tok) == before
    with pytest.raises(ValueError):
        build_causal_summary(dict(c_d, **future), tok)


def test_summary_thought_hallucination_and_empty_container():
    tok = CharTokenizer()
    c_d = public([dict(role="assistant", content="Thought: dragonfruit 9 is in fridge 8.\nAction: look"),
        dict(role="user", content="You are at table 1.")])
    summary = build_causal_summary(c_d, tok)
    assert "dragonfruit" not in summary and "fridge 8" not in summary
    assert "empty" not in summary.lower()
    assert len(tok.encode(summary)) <= 256


def test_history_truncation_cannot_restore_deleted_sightings():
    tok = CharTokenizer()
    history = [dict(role="assistant", content="Action: look"), dict(role="user", content="secretpear 8 in cabinet 7")]
    for i in range(20):
        history += [dict(role="assistant", content="Thought: "+"x"*300+"\nAction: look"),
                    dict(role="user", content="You are at table 1."+"y"*100)]
    c_d = public(history)
    with pytest.raises(ValueError):
        build_causal_summary(c_d, tok)
    clipped = truncate_student_public(c_d, tok)
    assert len(template_ids(tok, student_messages(clipped))) <= 7840
    assert clipped["goal"] == c_d["goal"] and clipped["obs"] == c_d["obs"] and clipped["admissible"] == c_d["admissible"]
    assert len(clipped["history_messages"]) % 2 == 0
    assert "secretpear" not in json.dumps(clipped)
    summary = build_causal_summary(clipped, tok)
    assert "secretpear" not in summary
    assert len(template_ids(tok, teacher_messages(clipped, summary, tok))) + 96 <= 8192


def test_summary_temporal_facts_and_local_invalid_scope():
    tok = CharTokenizer()
    history = [dict(role="assistant", content="Action: look"), dict(role="user", content="You are at box 1."),
        dict(role="assistant", content="Thought: apple 9 here\nAction: take apple 2"),
        dict(role="user", content="Nothing happens.")]
    c_d = public(history)
    value = build_causal_summary(c_d, tok)
    assert value == build_causal_summary(deepcopy(c_d), tok)
    assert "take apple 2" in value and digest("You are at box 1.")[:16] in value
    assert "apple 9" not in value


@pytest.mark.parametrize("seed", range(5))
def test_full_vocab_gated_kl_formula_bounds(seed):
    torch.manual_seed(seed)
    x, y = torch.randn(5, 19, requires_grad=True), torch.randn(5, 19)*30
    p0, q = x.detach().log_softmax(-1), y.log_softmax(-1)
    target = gated_target(p0, q)
    delta = q-p0
    u = delta.sigmoid()*delta.clamp(-2, 2)
    explicit = p0.exp()*u.exp()
    explicit = (explicit/explicit.sum(-1, keepdim=True)).log()
    assert torch.allclose(target, explicit, atol=2e-6)
    lp = x.log_softmax(-1)
    k = reverse_kl(lp, target)
    assert torch.all(k >= -2e-6) and torch.all(k <= 4)
    assert torch.allclose(k, (lp.exp()*(lp-target)).sum(-1), atol=1e-7)
    assert not target.requires_grad


def test_identity_kl_exact_zero_gradient_and_negative_rejection():
    logits = torch.tensor([[2.0, -4.0, 1.0]], requires_grad=True)
    lp = logits.log_softmax(-1)
    k = reverse_kl(lp, gated_target(lp.detach(), lp.detach()))
    k.sum().backward()
    assert torch.count_nonzero(k) == 0 and torch.count_nonzero(logits.grad) == 0
    q = torch.tensor([[-1e4, -1e4, 0.0]]).log_softmax(-1)
    strong = reverse_kl(lp.detach(), gated_target(lp.detach(), q))
    assert 0 <= float(strong) <= 4


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_fail_closed(bad):
    p = torch.zeros(1, 3).log_softmax(-1)
    q = p.clone()
    q[0, 0] = bad
    with pytest.raises(FloatingPointError):
        gated_target(p, q)
    with pytest.raises(FloatingPointError):
        reverse_kl(q, p)
    with pytest.raises(FloatingPointError):
        selection_distribution([None, bad])
    with pytest.raises(FloatingPointError):
        rl_step_loss(torch.tensor([bad]), torch.zeros(1), 1)


def test_selection_missing_and_ties():
    p = torch.zeros(2, 3).log_softmax(-1)
    assert action_score(p, p, [False, False]) is None
    assert selection_distribution([None]*4) == ([0.25]*4, True)
    probs, fallback = selection_distribution([1.0, None, 1.0, 0.0])
    assert probs == [0.45, 0.05, 0.45, 0.05] and not fallback


def test_rl_fixed_denominator_no_std_and_shared_prefix_zero():
    advantages = relative_advantages([1, 0, 0, 0])
    assert advantages == [0.75, -0.25, -0.25, -0.25]
    x = torch.tensor([0.01, -0.02], requires_grad=True)
    lp = x.log_softmax(-1)
    old = lp.detach()
    shared = sum(rl_step_loss(lp, old, a) for a in advantages)
    shared.backward()
    assert torch.count_nonzero(x.grad) == 0
    one = rl_step_loss(torch.zeros(1), torch.zeros(1), 0.75)
    three = rl_step_loss(torch.zeros(3), torch.zeros(3), 0.75)
    assert torch.allclose(three, 3*one)
    assert float(one) == pytest.approx(-0.75/19200)


def test_action_span_excludes_thought_delimiters_eos_and_cross_token():
    tok = CharTokenizer()
    text = "Thought: fridge 9\nAction: look"
    raw = tok.encode(text)+[1]
    decoded, mask = token_action_mask(tok, raw, {1})
    assert decoded == text and sum(mask) == 4 and not mask[-1]
    assert "".join(tok.decode([t]) for t, m in zip(raw, mask) if m) == "look"
    assert not any(token_action_mask(tok, tok.encode("Thought: look"), {1})[1])
    class CrossTokenizer:
        def decode(self, ids, skip_special_tokens=True):
            return "".join({0: "Action: lo", 1: "ok"}[i] for i in ids)
    assert token_action_mask(CrossTokenizer(), [0, 1], set())[1] == [False, True]


def test_qwen3_lora_zero_drift_actor_audit_and_no_teacher_decode():
    tok = TinyTokenizer()
    base = tiny_model()
    prompt, response = [2, 3, 4], [5, 6, 7]
    before = response_logprobs(base, prompt, response).detach()
    model = attach_v4_lora(base)
    after = response_logprobs(model, prompt, response)
    assert torch.equal(before, after)
    assert model.is_gradient_checkpointing
    ledger = TokenLedger()
    first = sample_action_step(model, tok, public(), "sample", ("seed", 1), ledger)
    forced = forced_cached_logprobs(model, first.prompt_ids, first.raw_token_ids, ledger)
    assert (forced-torch.tensor(first.behavior_logprobs)).abs().max() <= 1e-3
    lp = response_logprobs(model, first.prompt_ids, first.raw_token_ids, ledger, grad=True)
    error = float((sampled_logprobs(lp, first.raw_token_ids).detach()-torch.tensor(first.behavior_logprobs)).abs().max())
    assert error <= 2e-5
    greedy = greedy_action_step(model, tok, public(), "greedy", ledger)
    expected = response_logprobs(model, greedy.prompt_ids, greedy.raw_token_ids)
    assert expected.argmax(-1).tolist() == greedy.raw_token_ids
    response_logprobs(model, prompt, response, ledger, teacher=True, positions=[0, 2])
    assert ledger.snapshot()["teacher_decode_tokens"] == 0
    assert ledger.snapshot()["train_gen_tokens"] == len(first.raw_token_ids)+len(greedy.raw_token_ids)


def test_differentiable_cache_preserves_prefix_gradients():
    model = attach_v4_lora(tiny_model())
    prompt, response = [2, 3, 4], [5, 6, 7, 8, 9, 10, 11]
    params = [p for p in model.parameters() if p.requires_grad]
    full = response_logprobs(model, prompt, response, grad=True)
    cached = forced_cached_logprobs(model, prompt, response, grad=True)
    torch.testing.assert_close(cached, full, atol=2e-5, rtol=0)
    expected = torch.autograd.grad(full[-1, response[-1]], params)
    actual = torch.autograd.grad(cached[-1, response[-1]], params)
    assert any(g.abs().max() > 1e-5 for g in expected)
    for got, want in zip(actual, expected):
        torch.testing.assert_close(got, want, atol=2e-6, rtol=1e-4)


def science_receipt():
    model = attach_v4_lora(tiny_model(19))
    params = [p for p in model.parameters() if p.requires_grad]
    initial = [p.detach().clone() for p in params]
    ledger = TokenLedger()
    buffers = StreamingGradients(model)
    forests = 3
    calls = 0
    teacher_target = []
    for f in range(forests):
        prompt, raw = [2, 3+f, 5], [6, 7, 8]
        q = response_logprobs(model, [2, 11+f, 12, 5], raw, ledger, teacher=True)
        calls += 1
        lp = response_logprobs(model, prompt, raw, ledger, grad=True)
        target = gated_target(lp.detach(), q)
        teacher_target.append(target)
        buffers.backward(0.01*reverse_kl(lp, target).sum()/4800, "opd")
        for j, advantage in enumerate(relative_advantages([1, 0, 1, 0])):
            suffix = [5+j, 12, 9+f]
            lp = response_logprobs(model, prompt, suffix, ledger, grad=True)
            selected = sampled_logprobs(lp, suffix)
            buffers.backward(rl_step_loss(selected, selected.detach(), advantage), "rl")
        buffers.commit_forest()
    buffers.assign_mean()
    streamed = [p.grad.detach().clone() for p in params]
    model.zero_grad(set_to_none=True)
    loss = 0
    for f in range(forests):
        prompt, raw = [2, 3+f, 5], [6, 7, 8]
        lp = response_logprobs(model, prompt, raw, grad=True)
        loss = loss + 0.01*reverse_kl(lp, teacher_target[f]).sum()/4800
        for j, advantage in enumerate(relative_advantages([1, 0, 1, 0])):
            suffix = [5+j, 12, 9+f]
            lp = response_logprobs(model, prompt, suffix, grad=True)
            selected = sampled_logprobs(lp, suffix)
            loss = loss + rl_step_loss(selected, selected.detach(), advantage)
    (loss/forests).backward()
    error = max(float((p.grad-g).abs().max()) for p, g in zip(params, streamed))
    assert error < 1e-6
    assert max(float(g.abs().max()) for g in streamed) > 0
    model.zero_grad(set_to_none=True)
    optimizer = torch.optim.AdamW(params, lr=1e-5, betas=(0.9, 0.999), eps=1e-8, weight_decay=0)
    receipt = buffers.step(optimizer)
    changed = max(float((p.detach()-p0).abs().max()) for p, p0 in zip(params, initial))
    assert changed > 0 and all(torch.isfinite(p).all() for p in params)
    assert calls == forests
    return dict(model="transformers.Qwen3ForCausalLM; random local CPU fixture, not pretrained 8B",
        torch_version=torch.__version__, forests=forests, streaming_max_abs_gradient_error=error,
        teacher_forwards=calls, teacher_decode_tokens=ledger.snapshot()["teacher_decode_tokens"],
        parameter_max_abs_change=changed, adamw=receipt, costs=ledger.snapshot())


def test_real_cpu_qwen3_streaming_gradient_equivalence():
    receipt = science_receipt()
    assert receipt["teacher_decode_tokens"] == 0


def test_teacher_compatibility_rejection():
    student, teacher = tiny_model(), tiny_model(12)
    teacher.requires_grad_(False)
    tok = TinyTokenizer()
    validate_teacher_compatibility(student, tok, teacher, tok)
    changed = deepcopy(tok)
    changed.chat_template = "different"
    with pytest.raises(ValueError):
        validate_teacher_compatibility(student, tok, teacher, changed)
    teacher.config.vocab_size += 1
    with pytest.raises(ValueError):
        validate_teacher_compatibility(student, tok, teacher, tok)


def fixture_manifest(tmp_path):
    data = tmp_path / "data"
    for split in ("train", "valid_seen", "valid_unseen"):
        for task in TASK_TYPES:
            for i in range(2):
                path = data / "json_2.1.1" / split / (task+"-Apple-None-Table-"+str(i)) / "trial" / "game.tw-pddl"
                path.parent.mkdir(parents=True)
                path.write_text(split+task+str(i), encoding="utf-8")
    manifest_dir = tmp_path / "manifest"
    build_manifest(data, manifest_dir, require_official_counts=False)
    return data, manifest_dir / "manifest.json"


def test_full_manifest_hashes_stream_and_stage0_strata(tmp_path):
    data, path = fixture_manifest(tmp_path)
    pools = load_manifest(path, require_official_counts=False)
    assert len(stage0_subset(pools["train"])) == 12
    stream = list(itertools.islice(train_stream(pools["train"]), 24))
    assert set(r["task_id"] for _, r in stream[:12]) == set(r["task_id"] for r in pools["train"])
    assert stream == list(itertools.islice(train_stream(pools["train"]), 24))
    assert [r["task_id"] for _, r in stream[:12]] != [r["task_id"] for _, r in stream[12:]]
    with pytest.raises(ValueError):
        load_manifest(path)
    game = Path(pools["train"][0]["game_file"])
    game.write_text("tamper", encoding="utf-8")
    with pytest.raises(ValueError):
        load_manifest(path, require_official_counts=False)


def test_manifest_rejects_content_overlap(tmp_path):
    data, path = fixture_manifest(tmp_path)
    train = next((data/"json_2.1.1/train").rglob("game.tw-pddl"))
    valid = next((data/"json_2.1.1/valid_seen").rglob("game.tw-pddl"))
    valid.write_bytes(train.read_bytes())
    with pytest.raises(ValueError, match="content"):
        build_manifest(data, tmp_path/"overlap", require_official_counts=False)


class ShortEnv:
    """Real adapter over the deterministic household fixture; test-only L=3."""
    def __new__(cls, game_file, seed, max_steps, protocol, max_active_envs):
        return AlfworldAdapter(game_file, seed=seed, max_steps=3, protocol=protocol, max_active_envs=max_active_envs)


def scripted_actor(tokenizer, ledger):
    def act(public, event_id, key):
        text = "Thought: Keep the exact public history.\nAction: look"
        raw = tokenizer.encode(text)
        ledger.add_event(event_id, raw)
        return ActionStep(event_id, [2, 3], raw, [-1.0]*len(raw),
            token_action_mask(tokenizer, raw, {1})[1], text, "look", False, int(digest(key)[:15], 16))
    return act


@pytest.mark.parametrize("arm", ALL_ARMS)
def test_seven_arms_fresh_leaves_replay_and_accounting(arm):
    tok, ledger = CharTokenizer(), TokenLedger()
    task = dict(task_id="train/fixture", game_file="synthetic://pick_and_place_simple/0")
    scores, rl = [], []
    def score(public, draw):
        scores.append(public["t"])
        return float(public["t"])
    forest = collect_forest(task, arm, 0, scripted_actor(tok, ledger), tok, ledger, remaining=24000,
        scout_score=score, train_rl=lambda event, advantage: rl.append((event.draw.event_id, advantage)), env_factory=ShortEnv,
        cfg=SimpleNamespace(**(Config().to_dict() | {"L": 3})))
    assert len(forest.leaves) == 4 and len(set(forest.replay_digests)) == 1
    assert all(t.raw_done or t.L_stop for t in forest.leaves)
    assert all(e.draw.text.startswith("Thought:") for t in forest.leaves for e in t.events)
    leaf_ids = [{e.draw.event_id for e in t.events} for t in forest.leaves]
    assert all(not a.intersection(b) for i, a in enumerate(leaf_ids) for b in leaf_ids[i+1:])
    seeds = [t.events[0].draw.rng_seed for t in forest.leaves]
    assert len(set(seeds)) == 4
    assert forest.train_gen_tokens == ledger.snapshot()["train_gen_tokens"]
    assert forest.train_gen_tokens == forest.compact()["resp_tokens"]
    assert len(rl) == sum(len(t.events) for t in forest.leaves)
    if arm in ("B0", "B0m", "B2"):
        assert forest.depth == 0
    if arm == "B0":
        assert forest.scout is None
    elif arm in ("B2", "M1", "M2", "C1"):
        assert len(scores) == 3
    else:
        assert not scores
    if forest.scout:
        assert all(t.prefix_event_ids == tuple(e.draw.event_id for e in forest.scout.events[:forest.depth]) for t in forest.leaves)
        env = ShortEnv(task["game_file"], 20261201, 50, "v2", 1)
        try:
            root = env.reset()
            forest.scout.events[0].before_digest = "tampered"
            with pytest.raises(DeterminismError):
                replay_prefix(env, root, forest.scout, forest.depth, ledger)
        finally:
            env.close()
    with pytest.raises(ValueError):
        collect_forest(task, arm, 1, None, tok, ledger, remaining=0)


def test_actual_trainer_single_teacher_pass_and_real_update():
    model, tok = attach_v4_lora(tiny_model()), TinyTokenizer()
    trainer = ForestTrainer(model, tok)
    trainer.arm = "M2"
    c_d = public()
    raw = [5, 6, 7]
    prompt = template_ids(tok, student_messages(c_d))
    old = sampled_logprobs(response_logprobs(model, prompt, raw), raw).tolist()
    draw = ActionStep("trunk", prompt, raw, old, [False, True, True], "Thought: test\nAction: look", "look", False, 1)
    score = trainer.score_scout(c_d, draw)
    assert score is not None and trainer.ledger.snapshot()["teacher_decode_tokens"] == 0
    assert trainer.gradients.backward_calls["opd"] == 1
    assert trainer.ledger.counters["shared_teacher_prefill"] == trainer.ledger.counters["teacher_prefill_tokens"]
    for j, advantage in enumerate(relative_advantages([1, 0, 0, 0])):
        trainer.train_rl(SimpleNamespace(draw=draw), advantage)
    trainer.gradients.commit_forest()
    result = trainer.update()
    assert result["update"] == 1 and result["forests"] == 1


def test_bf16_behavior_gate_requires_cached_mean_and_max(monkeypatch):
    raw = [0]*20
    draw = SimpleNamespace(prompt_ids=[1], raw_token_ids=raw, behavior_logprobs=[-1.0]*20)
    monkeypatch.setattr(trainer_module, "forced_cached_logprobs", lambda *a, **kw: torch.tensor(draw.behavior_logprobs))
    def trainer():
        return ForestTrainer(torch.nn.Linear(1, 1, bias=False).to(torch.bfloat16), TinyTokenizer())
    accepted = trainer()
    accepted.audit(torch.tensor([[-0.7]]+[[-0.99]]*19), draw)
    assert accepted.forced_cached_max_abs_error == 0 and accepted.behavior_mean_abs_error < 0.05
    for lp in (torch.full((20, 1), -0.94), torch.tensor([[-0.4]]+[[-1.0]]*19)):
        with pytest.raises(FloatingPointError):
            trainer().audit(lp, draw)
    monkeypatch.setattr(trainer_module, "forced_cached_logprobs", lambda *a, **kw: torch.full((20,), -0.998))
    with pytest.raises(FloatingPointError):
        trainer().audit(torch.full((20, 1), -1.0), draw)


def test_fp32_output_projection_preserves_bf16_backbone_and_lora_gradient():
    model = tiny_model().to(torch.bfloat16)
    weight = model.lm_head.weight.detach().float().clone()
    stabilize_output_projection(model)
    head = model.lm_head
    stabilize_output_projection(model)
    assert model.lm_head is head and torch.equal(head.weight, weight)
    assert model.model.embed_tokens.weight.dtype == torch.bfloat16
    assert head.weight.dtype == torch.float32
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        assert head(torch.ones(1, 16, dtype=torch.bfloat16)).dtype == torch.float32
    model = attach_v4_lora(model)
    output_dtypes = []
    head.register_forward_hook(lambda module, inputs, output: output_dtypes.append(output.dtype))
    cfg = SimpleNamespace(**(Config().to_dict() | {"max_new_tokens": 3}))
    draw = sample_action_step(model, TinyTokenizer(), public(), "fp32-head", 1, TokenLedger(), cfg)
    original_behavior = list(draw.behavior_logprobs)
    lp = response_logprobs(model, draw.prompt_ids, draw.raw_token_ids, grad=True)
    (-sampled_logprobs(lp, draw.raw_token_ids).sum()).backward()
    grads = [p.grad for name, p in model.named_parameters() if "lora_B" in name]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    assert max(float(g.abs().max()) for g in grads) > 0
    assert not head.weight.requires_grad and head.weight.grad is None
    forced = forced_cached_logprobs(model, draw.prompt_ids, draw.raw_token_ids)
    assert torch.allclose(forced, torch.tensor(original_behavior), atol=1e-3, rtol=0)
    assert draw.behavior_logprobs == original_behavior
    assert len(output_dtypes) == 2*len(draw.raw_token_ids)+1
    assert set(output_dtypes) == {torch.float32}


@pytest.mark.parametrize("distinct_parameter", [False, True])
def test_fp32_output_projection_rejects_tied_head(distinct_parameter):
    model = tiny_model().to(torch.bfloat16)
    embedding = model.model.embed_tokens.weight
    model.lm_head.weight = torch.nn.Parameter(embedding.detach()) if distinct_parameter else embedding
    original = embedding.detach().clone()
    with pytest.raises(ValueError, match="untied"):
        stabilize_output_projection(model)
    assert model.model.embed_tokens.weight.dtype == torch.bfloat16
    assert torch.equal(embedding, original)


def test_later_behavior_failure_replays_current_draw_and_persists(tmp_path, monkeypatch):
    trainer = ForestTrainer(torch.nn.Linear(1, 1, bias=False).to(torch.bfloat16), TinyTokenizer())
    draw = ActionStep("failed-21", [1, 2], [0]*20, [-1.0]*20, [False]+[True]*19,
        "Thought: preserve", "look", False, 123)
    original = deepcopy(draw)
    calls = []
    def replay(model, prompt, raw, ledger, **kwargs):
        calls.append((list(prompt), list(raw), kwargs["temperature"]))
        return torch.full((20,), -1.0)
    monkeypatch.setattr(trainer_module, "forced_cached_logprobs", replay)
    trainer.audit(torch.full((20, 1), -1.0), draw)
    with pytest.raises(FloatingPointError) as error:
        trainer.audit(torch.tensor([[-0.49]]+[[-1.0]]*19), draw)
    diagnostic = error.value.v4_behavior_diagnostic
    assert len(calls) == 2 and calls[-1] == ([1, 2], [0]*20, 0.8)
    assert diagnostic["event_id"] == "failed-21" and diagnostic["max_abs"] > 0.50
    assert diagnostic["signed_differences"][0] == pytest.approx(0.51)
    assert diagnostic["forced_cached_max_abs"] == 0
    assert diagnostic["action_mask"] == draw.action_mask
    assert diagnostic["behavior_logprobs"] == draw.behavior_logprobs and draw == original
    assert trainer.updates == 0 and trainer.gradients.forests == 0
    monkeypatch.setattr("w2s.gpu_admission.admit_gpu", lambda *a, **kw: nullcontext())
    monkeypatch.setattr(trainer_module, "load_manifest", lambda *a: {})
    monkeypatch.setattr(trainer_module, "load_models", lambda *a, **kw: (None, None))
    def fail(*args, **kwargs):
        raise error.value
    monkeypatch.setattr(trainer_module, "stage0_verify", fail)
    output = tmp_path / "stage0"
    plan = dict(working_dir=str(tmp_path), manifest=str(tmp_path/"manifest.json"),
        run_dir=str(tmp_path), state_dir=str(tmp_path/"state"))
    with pytest.raises(FloatingPointError):
        trainer_module.execute_stage(plan, "stage0_verify", None, output)
    assert json.loads((output/"behavior_audit_failure.json").read_text()) == diagnostic
    assert not list(output.glob("*.tmp"))
    status = json.loads((output/"status.json").read_text())
    assert status["status"] == "failed" and status["retry"] is False


def test_normalized_execution_replay_preserves_raw_mask_and_logprobs():
    tok, ledger = CharTokenizer(), TokenLedger()
    draws = []
    def actor(public, event_id, key):
        draw = scripted_actor(tok, ledger)(public, event_id, key)
        draw.text = "Thought: preserve raw.\nAction: LOOK."
        draw.action = "LOOK."
        draws.append((draw, list(draw.action_mask), list(draw.behavior_logprobs)))
        return draw
    task = dict(task_id="train/normalized", task_type=TASK_TYPES[0], game_file="synthetic://pick_and_place_simple/0")
    cfg = SimpleNamespace(**(Config().to_dict() | {"L": 3}))
    forest = collect_forest(task, "B1", 0, actor, tok, ledger, remaining=24000, env_factory=ShortEnv, cfg=cfg)
    assert all(e.executed_action == "look" for e in forest.scout.events)
    env = ShortEnv(task["game_file"], 20261201, 50, "v2", 1)
    try:
        record, history = replay_prefix(env, env.reset(), forest.scout, 2, ledger)
        assert record.t == 2 and "LOOK." in history[0]["content"]
    finally:
        env.close()
    result = eval_runner.evaluate(None, tok, [task], cfg=cfg, env_factory=ShortEnv, actor=actor)
    assert result["tasks"][0]["invalid_actions"] == 0
    assert all(draw.action_mask == mask and draw.behavior_logprobs == lp for draw, mask, lp in draws)


def test_failed_forest_preserves_partial_decode_costs(monkeypatch):
    trainer = ForestTrainer(attach_v4_lora(tiny_model()), TinyTokenizer())
    def fail(*args, **kwargs):
        trainer.ledger.add_event("partial", [5, 6])
        raise RuntimeError("injected failure")
    monkeypatch.setattr(trainer_module, "collect_forest", fail)
    with pytest.raises(RuntimeError) as error:
        trainer.forest(dict(task_id="train/one"), "M2", 0, remaining=24000)
    assert error.value.v4_costs["train_gen_tokens"] == 2
    assert trainer.gradients.forests == 0 and trainer.updates == 0


def test_external_teacher_identical_context_and_single_forward(monkeypatch):
    model, teacher, tok = attach_v4_lora(tiny_model()), tiny_model(17), TinyTokenizer()
    teacher.requires_grad_(False)
    trainer = ForestTrainer(model, tok, teacher=teacher)
    trainer.arm = "C1"
    prompt, raw = [2, 3, 4], [5, 6]
    old = sampled_logprobs(response_logprobs(model, prompt, raw), raw).tolist()
    draw = ActionStep("c1", prompt, raw, old, [True, True], "Action: look", "look", False, 1)
    calls = []
    original = trainer_module.response_logprobs
    def record(model_arg, prompt_arg, raw_arg, *args, **kwargs):
        calls.append((model_arg is teacher, list(prompt_arg), kwargs.get("teacher", False)))
        return original(model_arg, prompt_arg, raw_arg, *args, **kwargs)
    monkeypatch.setattr(trainer_module, "response_logprobs", record)
    trainer.score_scout(public(), draw)
    assert calls == [(True, prompt, True), (False, prompt, False)]
    assert trainer.ledger.snapshot()["teacher_decode_tokens"] == 0


def test_pure_greedy_eval_and_stop(monkeypatch):
    calls = []
    tok = CharTokenizer()
    def greedy(model, tokenizer, c_d, event_id, ledger, cfg):
        assert set(c_d) == {"t", "goal", "obs", "admissible", "history_messages"}
        calls.append(deepcopy(c_d))
        return scripted_actor(tok, ledger)(c_d, event_id, event_id)
    monkeypatch.setattr(eval_runner, "greedy_action_step", greedy)
    task = dict(task_id="eval/fixture", task_type=TASK_TYPES[0], game_file="synthetic://pick_and_place_simple/0")
    cfg = SimpleNamespace(**(Config().to_dict() | {"L": 3}))
    result = eval_runner.evaluate(None, tok, [task], cfg=cfg, env_factory=ShortEnv)
    assert len(calls) == 3 and result["tasks"][0]["steps"] == 3 and result["tasks"][0]["L_stop"]
    assert result["costs"]["teacher_prefill_tokens"] == result["costs"]["teacher_decode_tokens"] == 0
    assert result["costs"]["eval_gen_tokens"] == result["tasks"][0]["resp_tokens"]
    assert "train_gen_tokens" not in result["costs"]
    with pytest.raises(InterruptedError):
        eval_runner.evaluate(None, tok, [task], cfg=cfg, env_factory=ShortEnv, stop=lambda: True)


def test_stage1_complete_forest_threshold_and_final_budget_report(tmp_path, monkeypatch):
    cfg = SimpleNamespace(**(Config().to_dict() | {"stage1_arm_budget_tokens": 70,
        "update_batch_tokens": 20, "c_max_b0": 20}))
    class FakeTrainer:
        def __init__(self, model, tokenizer, **kwargs):
            self.ledger = TokenLedger()
            self.updates = 0
            self.max_behavior_error = 0
            self.behavior_mean_abs_error = 0
            self.forced_cached_max_abs_error = None
            self.first_behavior_diagnostic = None
            self.gradients = SimpleNamespace(forests=0)
        def forest(self, task, arm, index, remaining):
            assert remaining >= 20
            self.ledger.add_event(str(index), [1]*12)
            self.gradients.forests += 1
            return SimpleNamespace(train_gen_tokens=12, compact=lambda: dict(arm=arm, tokens=12))
        def update(self):
            self.updates += 1
            self.gradients.forests = 0
            return dict(update=self.updates)
    monkeypatch.setattr(trainer_module, "ForestTrainer", FakeTrainer)
    monkeypatch.setattr(trainer_module, "evaluate", lambda *args, **kwargs: dict(success_rate=0.0, tasks=[]))
    model = attach_v4_lora(tiny_model())
    pools = dict(train=[dict(task_id="train/one")], valid_seen=[], valid_unseen=[])
    result = trainer_module.run_arm(model, TinyTokenizer(), pools, "B0", tmp_path, cfg=cfg)
    # 5 complete forests use 60 tokens: two >=20-token updates, one pending
    # forest remains explicitly billed but unstepped; no padded tail/extra step.
    assert result["train_gen_tokens"] == 60 and result["updates"] == 2
    assert result["budget_shortfall"] == 10 and result["pending_unstepped_tokens"] == 12
    assert result["pending_unstepped_forests"] == 1
    assert (tmp_path/"final_adapter").is_dir() and not (tmp_path/"latest_adapter").exists()
    assert artifact_bytes(tmp_path) <= 140*2**20


@pytest.mark.parametrize("nonzero,c1_eligible", [(True, True), (True, False), (False, True)])
@pytest.mark.parametrize("forest_tokens", [6000, 2000])
@pytest.mark.parametrize("probe_error", [None, "oom", "numeric"])
def test_stage0_exact_strata_real_update_gate_and_c1_independence(tmp_path, monkeypatch, nonzero, c1_eligible, forest_tokens, probe_error):
    model, teacher, tok = attach_v4_lora(tiny_model()), tiny_model(21), TinyTokenizer()
    teacher.requires_grad_(False)
    visits = []
    class FakeTrainer:
        def __init__(self, model_arg, tokenizer_arg, **kwargs):
            self.gradients = SimpleNamespace(forests=0)
            self.score_values, self.probe_scores, self.score_entropies = [], [], []
            self.ledger = TokenLedger()
            self.max_behavior_error = 0
            self.behavior_mean_abs_error = 0
            self.forced_cached_max_abs_error = None
            self.first_behavior_diagnostic = None
        def forest(self, task, arm, index, remaining):
            visits.append((arm, task["task_type"], task["task_id"]))
            self.gradients.forests += 1
            self.ledger.add_event(str(index), [1]*forest_tokens)
            self.score_values.append(0.1 if nonzero else 0.0)
            self.probe_scores.append(0.2)
            self.score_entropies.append(1.0)
            return SimpleNamespace(train_gen_tokens=forest_tokens, compact=lambda: dict(arm=arm))
        def update(self):
            assert self.gradients.forests * forest_tokens >= 32768
            parameter = next(p for p in model.parameters() if p.requires_grad)
            optimizer = torch.optim.AdamW([parameter], lr=1e-5)
            parameter.sum().backward()
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            self.gradients.forests = 0
            return dict(actual_adamw_step=True)
    probes = []
    def probe(*args, **kwargs):
        probes.append(kwargs["teacher"] is model)
        if kwargs["teacher"] is not model and probe_error:
            if probe_error == "oom":
                raise torch.cuda.OutOfMemoryError("C1 probe resource fixture")
            raise FloatingPointError("nonfinite probe fixture")
        return dict(eligible=True if kwargs["teacher"] is model else c1_eligible)
    monkeypatch.setattr(trainer_module, "ForestTrainer", FakeTrainer)
    monkeypatch.setattr(trainer_module, "longest_sequence_probe", probe)
    tasks = [dict(task_id=f"train/{task}/{i}", task_type=task) for task in TASK_TYPES for i in range(2)]
    if probe_error == "numeric":
        with pytest.raises(FloatingPointError):
            trainer_module.stage0_verify(model, tok, dict(train=tasks), tmp_path, lambda: (teacher, tok))
        return
    report = trainer_module.stage0_verify(model, tok, dict(train=tasks), tmp_path, lambda: (teacher, tok))
    assert report["gate_passed"] is nonzero
    assert report["c1_vram_eligible"] is (False if probe_error == "oom" else c1_eligible)
    if probe_error == "oom":
        assert report["longest_c1"]["oom"] and report["longest_c1"]["resource_only"]
    assert probes == [False, True]
    forests_per_arm = max(6, (32768 + forest_tokens - 1)//forest_tokens)
    assert len(visits) == 2*forests_per_arm and len({v[2] for v in visits}) == 12
    for arm in ("M1", "M2"):
        assert {v[1] for v in visits if v[0] == arm} == set(TASK_TYPES)
    assert report["teacher_decode_tokens"] == 0
    assert report["train_gen_tokens"] == 2*forests_per_arm*forest_tokens
    assert all(row["forests"] == forests_per_arm for row in report["arms"])
    assert all(row["updates"][0]["actual_adamw_step"] for row in report["arms"])


def test_adapter_only_serialization_no_optimizer_or_logits(tmp_path):
    model = attach_v4_lora(tiny_model())
    save_adapter(model, tmp_path)
    save_adapter(model, tmp_path)
    save_adapter(model, tmp_path, "final_adapter")
    assert artifact_bytes(tmp_path) < 140*2**20
    names = [p.name for p in tmp_path.rglob("*")]
    assert "adapter_model.safetensors" in names
    assert not any("optimizer" in n or "logits" in n or n == "gradients.npz" for n in names)
    (tmp_path/"gradients.npz").write_bytes(b"bad")
    with pytest.raises(RuntimeError):
        artifact_bytes(tmp_path)


def queue_plan(tmp_path):
    _, manifest = fixture_manifest(tmp_path)
    return dict(schema_version=1, protocol=PROTOCOL_VERSION, auto_stage2=False, local_test=True,
        config=Config().to_dict(), stage1_arms=list(STAGE1_ARMS), working_dir=str(tmp_path),
        code_dir=str(tmp_path), run_dir=str(tmp_path/"runs/v4"), state_dir=str(tmp_path/"runs/v4/state"),
        python=sys.executable, manifest=str(manifest), assets=[], allowed_gpu_uuids=[queue.OLD_GPU0],
        iteration_no_idle_wait=True, confirm_delay_seconds=0)


def idle_gpu():
    return dict(uuid=queue.OLD_GPU0, name="A800", used_mib=0, free_mib=80000, util_percent=0,
        processes_known=True, processes=[])


class FakeChild:
    pid = 1234
    def __init__(self, code):
        self.returncode = code
    def poll(self):
        return self.returncode


@pytest.mark.parametrize("field,value", [("hostname", "wrong"), ("ssh_port", 34591)])
def test_identity_rejects_mismatched_server(field, value):
    server = dict(hostname="cs-d225a-8d1f2-server", ssh_port=32186)
    server[field] = value
    with pytest.raises(ValueError):
        queue.validate_identity(server, "/root/blockdata/w2s_mvp", [queue.OLD_GPU0], hostname=server["hostname"])


def test_dual_server_whitelist_and_old_gpu0_only():
    for port, (host, root) in queue.SERVERS.items():
        queue.validate_identity(dict(hostname=host, ssh_port=port), root, [queue.OLD_GPU0], hostname=host)
    with pytest.raises(ValueError):
        queue.validate_identity(dict(hostname="cs-d225a-8d1f2-server", ssh_port=32186),
            "/root/blockdata/w2s_mvp", ["GPU-00000000-0000-0000-0000-000000000001"], hostname="cs-d225a-8d1f2-server")


def test_disk_gate_exact_binary_units():
    with pytest.raises(RuntimeError):
        queue.disk_gate(".", lambda _: SimpleNamespace(free=queue.MIN_FREE_BYTES-1))
    assert queue.disk_gate(".", lambda _: SimpleNamespace(free=queue.MIN_FREE_BYTES)) == queue.MIN_FREE_BYTES


@pytest.mark.parametrize("mode", ["stage0_false", "signal_zero", "child_failure", "disk_low", "stop", "recheck_busy"])
def test_queue_failure_paths_no_retry_or_later_stage(tmp_path, mode):
    plan = queue_plan(tmp_path)
    calls = []
    def popen(argv, **kwargs):
        calls.append(argv)
        output = Path(argv[argv.index("--output")+1])
        output.mkdir()
        atomic_json(output/"status.json", dict(status="completed"))
        atomic_json(output/"stage0_report.json", dict(gate_passed=mode != "stage0_false",
            causal_self_nonzero=mode != "signal_zero", c1_vram_eligible=False, measured_tokens_per_second=10))
        return FakeChild(1 if mode == "child_failure" else 0)
    if mode == "stop":
        Path(plan["run_dir"]).mkdir(parents=True)
        (Path(plan["run_dir"])/"STOP").touch()
    inventory = [0]
    def query():
        inventory[0] += 1
        gpu = idle_gpu()
        if mode == "recheck_busy" and inventory[0] > 1:
            gpu["processes"] = [dict(pid=999)]
            if inventory[0] > 2:
                waiting = queue.read(Path(plan["state_dir"])/"status.json")
                assert waiting["status"] == "waiting" and not waiting["jobs"]
                (Path(plan["run_dir"])/"STOP").touch()
        return [gpu]
    code = queue.run_queue(plan, local_test=True, query=query, sleep=lambda _: None, popen=popen,
        disk_usage=lambda _: SimpleNamespace(free=0 if mode == "disk_low" else 10*2**30))
    state = queue.read(Path(plan["state_dir"])/"status.json")
    if mode in ("stage0_false", "signal_zero"):
        assert state["status"] == "halted_stage0" and len(calls) == 1 and code == 1
    elif mode in ("stop", "recheck_busy"):
        assert state["status"] == "stopped" and not calls and code == 0
    elif mode == "disk_low":
        assert state["status"] == "failed" and not calls and code == 1
    else:
        assert state["status"] == "failed" and len(calls) == 1 and code == 1
    assert state["auto_stage2"] is False


@pytest.mark.parametrize("c1", [False, True])
def test_queue_success_frozen_order_c1_and_inherited_lock_env(tmp_path, c1):
    plan = queue_plan(tmp_path)
    calls, summaries = [], []
    def popen(argv, **kwargs):
        assert kwargs["env"]["W2S_QUEUE_LOCK_PROTOCOL"] == "inherited-v1"
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == queue.OLD_GPU0
        stage = argv[argv.index("--stage")+1]
        arm = argv[argv.index("--arm")+1] if "--arm" in argv else None
        calls.append((stage, arm))
        output = Path(argv[argv.index("--output")+1])
        output.mkdir()
        atomic_json(output/"status.json", dict(status="completed"))
        if stage == "stage0_verify":
            atomic_json(output/"stage0_report.json", dict(gate_passed=True, causal_self_nonzero=True,
                c1_vram_eligible=c1, measured_tokens_per_second=15))
        return FakeChild(0)
    assert queue.run_queue(plan, local_test=True, query=lambda: [idle_gpu()], sleep=lambda _: None,
        popen=popen, disk_usage=lambda _: SimpleNamespace(free=10*2**30),
        summarizer=lambda run, arms: summaries.append(arms)) == 0
    arms = list(STAGE1_ARMS)+( ["C1"] if c1 else [])
    assert calls == [("stage0_verify", None), ("init_eval", None)]+[("stage1_arm", a) for a in arms]
    assert summaries == [arms]
    assert queue.read(Path(plan["state_dir"])/"status.json")["status"] == "completed_screening"


def test_queue_rejects_auto_stage2_and_asset_tamper(tmp_path):
    plan = queue_plan(tmp_path)
    plan["auto_stage2"] = True
    with pytest.raises(ValueError):
        queue.check_plan(plan, local_test=True)
    plan["auto_stage2"] = False
    path = tmp_path/"asset"
    path.write_text("v1")
    plan["assets"] = [dict(path=str(path), sha256=file_sha(path))]
    queue.check_plan(plan, local_test=True)
    path.write_text("v2")
    with pytest.raises(ValueError):
        queue.check_assets(plan)


def test_stage1_holm_screening_and_no_auto_stage2(tmp_path):
    def evaluation(bits):
        tasks = [dict(task_id=str(i), won=won) for i, won in enumerate(bits)]
        return dict(tasks=tasks, success_rate=sum(bits)/len(bits))
    base = {split: evaluation([0, 0, 1, 1]) for split in ("valid_seen", "valid_unseen")}
    atomic_json(tmp_path/"init_eval/init_eval.json", base)
    for arm in STAGE1_ARMS:
        atomic_json(tmp_path/("stage1_"+arm)/"eval.json", base)
        atomic_json(tmp_path/("stage1_"+arm)/"status.json", dict(status="completed",
            train_gen_tokens=380000, updates=11, first_epoch_fraction=0.01))
    report = queue.stage1_summary(tmp_path, list(STAGE1_ARMS))
    assert len(report["comparisons"]) == 4 and report["auto_stage2"] is False
    assert all(r["p_raw"] == r["p_holm_screening"] == 1 for r in report["comparisons"])
    assert "Single training seed" in report["interpretation"]
