"""Offline acceptance for Slice A; no ALFWorld install, model downloads or GPU needed."""
from dataclasses import asdict, fields, FrozenInstanceError, replace
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest

from w2s.agentic.controllers import (ARMS, CandidateView, MethodController, NonOracleSelector,
                                    project_candidate, proposal_entropy)
from w2s.agentic.env_adapter import (ActionNormalizer, AlfworldAdapter, DeterminismError,
                                    NodeView, SyntheticALFWorldEnv, TASK_TYPES)
from w2s.agentic.ledger import AgenticLedger, Budget, BudgetExceededError, Cost, CostRateTable
from w2s.agentic.models import AgenticModelBackend
from w2s.agentic.mve_runner import (NODE_FIELDS, build_parser, exact_mcnemar, main,
                                    paired_bootstrap_ci, select_b_star, summarize, wilson_ci)
from w2s.agentic.tree_runner import Branch, TreeRunner


def view(**kwargs):
    default = dict(t=0, goal="Put a mug on table 1.", obs="You see cabinets.",
                   admissible=("look", "open cabinet 1", "open cabinet 2"),
                   history_messages=(("user", "You see cabinets."),), history_digest="a" * 64,
                   remaining_compute_units=100.0, remaining_env_steps=36, remaining_resets=3,
                   repeat_count=0, invalid_count=0, steps_since_progress=0, config_hash="b" * 64)
    return NodeView(**{**default, **kwargs})


def test_nodeview_exact_immutable_whitelist():
    assert {f.name for f in fields(NodeView)} == NODE_FIELDS
    assert not {"done", "won", "score", "reward", "future", "state_id", "expert_plan"} & NODE_FIELDS
    node = view()
    assert not hasattr(node, "__dict__")
    with pytest.raises((FrozenInstanceError, AttributeError, TypeError)):
        node.won = True
    with pytest.raises(FrozenInstanceError):
        node.obs = "changed"


def test_controller_future_shuffle_invariance():
    node = view()
    controller = MethodController("entropy_branch")
    future = [{"won": True, "score": 100, "future": [1, 2]}, {"won": False}]
    before = controller.decide(node, ["open cabinet 1", "open cabinet 2"])
    future.reverse()
    future[0]["won"] = True
    del future[:]
    assert before == controller.decide(node, ["open cabinet 1", "open cabinet 2"])


def test_selector_hidden_outcome_invariance():
    env = AlfworldAdapter("synthetic://pick_and_place_simple/0")
    root = env.reset()
    branch = Branch("a", ["open cabinet 1"], [root, env.step("open cabinet 1")])
    other = Branch("b", [], [root])
    selector = NonOracleSelector()
    before = selector.select([project_candidate(branch), project_candidate(other)])
    branch.y = 1
    branch.future = {"won": True, "score": 1e9}
    env._won = not env._won
    assert selector.select([project_candidate(branch), project_candidate(other)]) == before
    assert not hasattr(branch.steps[-1], "won")
    with pytest.raises(TypeError):
        selector.select([branch])


@pytest.mark.parametrize("text", ["Thought: search.\nAction: OPEN   CABINET 1.",
                                  '{"action":"open cabinet 1"}', "  Open Cabinet 1!!! ",
                                  'Thought: x\nAction: "open cabinet 1"'])
def test_action_normalization(text):
    result = ActionNormalizer().normalize(text, ["open cabinet 1", "look"])
    assert result.valid and result.action == "open cabinet 1"


def test_action_invalid_and_dedup():
    parser = ActionNormalizer()
    texts = ["open cabinet 1", "OPEN CABINET 1.", '{"action":"open cabinet 1"}', "look", "teleport"]
    assert parser.k_eff(texts, ["open cabinet 1", "look"]) == 2
    assert not parser.normalize("teleport", ["look"]).valid
    assert not parser.normalize('{"action":null}', ["look"]).valid
    assert proposal_entropy(["look", "LOOK."], ["look"]) == 0
    assert proposal_entropy(["look", "open cabinet 1"], ["look", "open cabinet 1"]) == pytest.approx(0.69314718056)


@pytest.mark.parametrize("task_type", TASK_TYPES)
def test_synthetic_six_task_types_require_multistep(task_type):
    env = SyntheticALFWorldEnv(f"synthetic://{task_type}/5", max_steps=12)
    assert not env.won
    history = []
    for _ in range(12):
        payload = {"goal": env.goal, "admissible": env.admissible_commands(), "history_messages": history}
        command = AgenticModelBackend._rank_actions(payload)[0]
        result = env.step(command)
        history += [("assistant", command), ("user", result["obs_raw"])]
        if result["done"]:
            break
    assert env.won and env.done and env.moves >= 3
    assert len(env.placed) == (2 if task_type == "pick_two_obj_and_place" else 0 if task_type == "look_at_obj_in_light" else 1)


def test_invalid_action_and_max_steps():
    env = SyntheticALFWorldEnv(max_steps=2)
    locations = dict(env.locations)
    assert env.step("teleport")["obs_raw"] == "Nothing happens."
    assert env.locations == locations and not env.won
    assert env.step("teleport")["done"] and not env.won
    with pytest.raises(RuntimeError):
        env.step("look")


def test_replay_digest_chain_and_isolation():
    env = AlfworldAdapter("synthetic://pick_and_place_simple/12", seed=17)
    root = env.reset()
    records = [root] + [env.step(a) for a in ["open cabinet 1", "INVALID", "open cabinet 2"]]
    original_actions = env.actions.copy()
    clone = AlfworldAdapter(env.game_file, seed=17)
    assert clone.replay(original_actions, [r.digest for r in records]) == records
    clone.step("look")
    assert env.actions == original_actions and env.records == records
    assert env.replay(original_actions, [r.digest for r in records[1:]]) == records


def test_replay_tamper_fails_closed():
    env = AlfworldAdapter("synthetic://pick_and_place_simple/0")
    root = env.reset()
    record = env.step("open cabinet 1")
    with pytest.raises(DeterminismError, match="step 1"):
        env.replay(["open cabinet 1"], [root.digest, "0" * 64])
    with pytest.raises(DeterminismError, match="Reset"):
        env.replay(["open cabinet 1"], ["0" * 64, record.digest])
    with pytest.raises(DeterminismError, match="length"):
        env.replay(["look"], ["a", "b", "c"])


def test_hashseed_subprocess_determinism():
    code = ('import json; from w2s.agentic.env_adapter import AlfworldAdapter; '
            'a=AlfworldAdapter("synthetic://pick_two_obj_and_place/2",17); '
            'a.reset(); [a.step(x) for x in ["open cabinet 1","INVALID","open cabinet 2"]]; '
            'print(json.dumps([s.digest for s in a.records]))')
    outputs = [subprocess.check_output([sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": seed,
                                                                       "PYTHONDONTWRITEBYTECODE": "1"}, text=True)
               for seed in ("1", "9876")]
    assert outputs[0] == outputs[1]


def test_evaluator_isolated_until_commit():
    env = AlfworldAdapter("synthetic://pick_and_place_simple/0")
    root = env.reset()
    branch = Branch("a", [], [root])
    with pytest.raises(RuntimeError):
        env.evaluate_committed(branch)
    env.mark_committed(branch)
    assert env.evaluate_committed(branch) == 0
    assert not hasattr(root, "won") and not hasattr(root, "reward")


def test_rates_json_and_validation(tmp_path):
    rates = CostRateTable.analytical_fallback()
    path = tmp_path / "cost_rates.json"
    rates.to_json(path)
    loaded = CostRateTable.from_json(path)
    assert asdict(loaded)["executor"] == rates.executor
    with pytest.raises(ValueError):
        CostRateTable(executor={"prefill": -1, "cached": .1, "decode": 1})


def test_ledger_conservation_and_jsonl(tmp_path):
    ledger = AgenticLedger(Budget(10, 8, 2), log_path=tmp_path / "events.jsonl")
    reservation = ledger.reserve("call", Cost(executor_decode=50))
    assert ledger.remaining().compute_units_limit == pytest.approx(9.5)
    ledger.release(reservation, Cost(executor_decode=20))
    ledger.charge_env("live", 2)
    ledger.charge_env("replay", 3)
    ledger.assert_conservation()
    assert ledger.total.live_steps == 2 and ledger.total.replay_steps == 3
    assert ledger.remaining().env_steps_limit == 3
    assert ledger.remaining().compute_units_limit == pytest.approx(9.8)
    assert len((tmp_path / "events.jsonl").read_text().splitlines()) == len(ledger.events)
    ledger.total.executor_decode += 1
    with pytest.raises(AssertionError):
        ledger.assert_conservation()


def test_reservation_overdraft_and_double_release():
    ledger = AgenticLedger(Budget(1, 1, 1))
    reservation = ledger.reserve("first", Cost(executor_decode=100, live_steps=1))
    with pytest.raises(BudgetExceededError):
        ledger.reserve("second", Cost(executor_decode=1))
    with pytest.raises(BudgetExceededError):
        ledger.reserve("second", Cost(replay_steps=1))
    with pytest.raises(BudgetExceededError):
        ledger.release(reservation, Cost(executor_decode=101))
    assert not reservation.released
    ledger.release(reservation)
    assert ledger.remaining() == Budget(1, 1, 1)
    with pytest.raises(ValueError):
        ledger.release(reservation)


def test_all_in_vs_actor_only_controller_charge():
    all_in = AgenticLedger(Budget(1, 2, 1), budget_mode="all_in")
    actor = AgenticLedger(Budget(1, 2, 1), budget_mode="actor_only")
    all_in.charge_model("controller", 20)
    actor.charge_model("controller", 20)
    assert all_in.remaining().compute_units_limit == pytest.approx(.2)
    assert actor.remaining().compute_units_limit == 1
    assert actor.summary()["all_in_cost"] == all_in.summary()["all_in_cost"]
    with pytest.raises(BudgetExceededError):
        all_in.charge_model("executor", 21)
    actor.charge_model("executor", 21)
    actor.assert_conservation()


def test_atomic_threaded_reservations():
    from concurrent.futures import ThreadPoolExecutor
    ledger = AgenticLedger(Budget(1, 10, 1))
    def reserve(_):
        try:
            return ledger.reserve("parallel", Cost(executor_decode=30))
        except BudgetExceededError:
            return None
    with ThreadPoolExecutor(max_workers=8) as pool:
        reservations = list(pool.map(reserve, range(8)))
    assert sum(r is not None for r in reservations) == 3
    for r in reservations:
        if r:
            ledger.release(r, r.cost)
    ledger.assert_conservation()


@pytest.mark.parametrize("b,c,expected", [(0, 0, 1), (6, 0, .03125), (10, 2, .03857421875),
                                            (1, 1, 1), (0, 1, 1)])
def test_exact_mcnemar(b, c, expected):
    assert exact_mcnemar(b, c) == pytest.approx(expected)
    assert exact_mcnemar(c, b) == pytest.approx(expected)


def test_paired_bootstrap_and_wilson():
    values = paired_bootstrap_ci([1, 1, 0], [0, 1, 0], seed=5)
    assert values == paired_bootstrap_ci([1, 1, 0], [0, 1, 0], seed=5)
    assert paired_bootstrap_ci([1] * 8, [0] * 8) == [1, 1]
    assert values[0] <= 1 / 3 <= values[1]
    assert wilson_ci(0, 10)[0] == 0
    assert wilson_ci(10, 10)[1] == 1
    with pytest.raises(ValueError):
        paired_bootstrap_ci([1], [])


def test_b_star_tie_breaks():
    scores = {arm: {"y_commit_rate": .5, "mean_all_in_cost": 1} for arm in ARMS[:5]}
    assert select_b_star(scores) == "entropy_branch"
    scores["independent_retry"]["mean_all_in_cost"] = .5
    assert select_b_star(scores) == "independent_retry"
    scores["single_react"]["y_commit_rate"] = .6
    assert select_b_star(scores) == "single_react"


def test_smoke_proposal_diversity_and_token_accounting():
    backend = AgenticModelBackend(smoke=True)
    messages = backend.messages(view())
    batch = backend.sample_proposals(messages, 4, 96, .8)
    assert batch == backend.sample_proposals(messages, 4, 96, .8)
    assert ActionNormalizer().k_eff(batch.texts, view().admissible) >= 2
    assert batch.cost.executor_prefill > 0
    assert batch.cost.executor_cached == batch.cost.executor_prefill * 3
    assert batch.cost.executor_decode == sum(map(len, batch.token_ids))
    worst = backend.worst_case(messages, 4, 96)
    assert worst.executor_decode >= batch.cost.executor_decode


def test_controller_json_calls_fully_charged():
    backend = AgenticModelBackend(smoke=True)
    ledger = AgenticLedger(Budget(100, 36, 3))
    controller = MethodController("llm_dynamic", backend, ledger)
    decision = controller.decide(view(), ["look", "open cabinet 1"])
    assert decision.decision == "fork" and decision.horizon == 6
    assert ledger.total.controller_prefill > 0 and ledger.total.controller_decode > 0
    assert ledger.total.executor_decode == 0
    assert ledger.summary()["all_in_cost"] > 0


def test_controller_waterline_skips_call():
    ledger = AgenticLedger(Budget(.001, 36, 3))
    controller = MethodController("llm_dynamic", AgenticModelBackend(smoke=True), ledger)
    assert controller.decide(view(remaining_compute_units=.001)).decision == "continue"
    assert not ledger.events


@pytest.mark.parametrize("arm", ARMS)
def test_seven_arms_run_real_multistep_logic(arm):
    ledger = AgenticLedger(Budget(100, 36, 3))
    adapter = AlfworldAdapter("synthetic://pick_clean_then_place_in_recep/0", 12, 12)
    result = TreeRunner(adapter, AgenticModelBackend(smoke=True, seed=12), arm, ledger).run()
    assert result.chosen.committed and result.y_any >= result.y_commit
    assert len(result.chosen.actions) >= 3
    assert result.cost["env_steps"] <= 36 and result.cost["reset_calls"] <= 3
    assert sum(b.committed for b in result.branches) == 1
    assert all(b.y is not None for b in result.branches)
    ledger.assert_conservation()
    if arm == "live_only":
        assert result.cost["reset_calls"] == 1
        assert result.cost["spec_steps"] == result.cost["replay_steps"] == 0
    if arm in ("fixed_branch", "entropy_branch", "llm_dynamic"):
        assert result.cost["spec_steps"] > 0 and len(result.branches) > 1


def test_budget_exhaustion_submits_without_model_call():
    ledger = AgenticLedger(Budget(0, 1, 1))
    result = TreeRunner(AlfworldAdapter("synthetic://pick_and_place_simple/0"),
                        AgenticModelBackend(smoke=True), "single_react", ledger).run()
    assert result.chosen.stop_reason == "budget_exhausted" and result.y_commit == 0
    assert result.cost["executor_decode"] == 0 and result.cost["live_steps"] == 0


def test_shared_prefix_speculation_does_not_change_live():
    adapter = AlfworldAdapter("synthetic://pick_and_place_simple/0")
    ledger = AgenticLedger(Budget(100, 36, 3))
    runner = TreeRunner(adapter, AgenticModelBackend(smoke=True), "fixed_branch", ledger)
    root = runner._reset(adapter)
    branch = runner._new_branch(adapter, steps=[root])
    child = runner.speculate(branch, "open cabinet 1", 2)
    assert adapter.actions == [] and child.actions
    assert ledger.total.live_steps == 0 and ledger.total.spec_steps == 2
    runner.commit(branch, "open cabinet 2")
    assert adapter.actions == ["open cabinet 2"] and ledger.total.live_steps == 1


@pytest.fixture
def manifest(tmp_path):
    partitions = {}
    for partition in ("train_smoke", "train_dev", "valid_seen", "valid_unseen", "train_sealed"):
        rows = [{"task_id": f"{partition}/{kind}/{i}", "partition": partition, "task_type": kind,
                 "scene_group": f"{partition}-{i}", "game_file": f"synthetic://{kind}/{partition}-{i}",
                 "game_sha256": hashlib.sha256(f"{partition}/{kind}/{i}".encode()).hexdigest(), "seed": 20261127}
                for i, kind in enumerate(TASK_TYPES)]
        content = "".join(json.dumps(row) + "\n" for row in rows).encode()
        (tmp_path / f"{partition}.jsonl").write_bytes(content)
        partitions[partition] = {"file": f"{partition}.jsonl", "count": len(rows), "sha256": hashlib.sha256(content).hexdigest()}
    path = tmp_path / "alfworld_manifest.json"
    path.write_text(json.dumps({"schema_version": 1, "kind": "synthetic_smoke_v1", "seed": 20261127,
                                "grammar_version": "2.1.1", "alfworld_data_root": str(tmp_path),
                                "task_types": TASK_TYPES, "partitions": partitions}), encoding="utf-8")
    return path


def test_smoke_four_stage_end_to_end(manifest, tmp_path):
    paths = {stage: tmp_path / stage for stage in ("preflight", "dev_calibrate", "seen_lock", "sealed_test")}
    required_status = {"status", "stage", "budget_mode", "processed_episodes", "target_episodes", "determinism_verified",
                       "leakage_audit_passed", "ledger_conserved", "gate_passed", "gate_reasons", "peak_cuda_gib",
                       "peak_reserved_cuda_gib", "wall_seconds", "mean_episode_seconds", "selected_b_star", "error"}
    for stage, output in paths.items():
        argv = ["--stage", stage, "--data-manifest", str(manifest), "--output", str(output), "--smoke"]
        if stage != "preflight":
            argv += ["--cost-rates", str(paths["preflight"] / "cost_rates.json")]
        if stage == "sealed_test":
            argv += ["--locked-config", str(paths["seen_lock"] / "locked_b_star.json")]
        assert main(argv) == 0, (output / "status.json").read_text()
        status = json.loads((output / "status.json").read_text())
        assert set(status) == required_status and status["status"] == "completed" and status["gate_passed"]
        assert status["processed_episodes"] == status["target_episodes"]
        for name in ("summary.json", "manifest.json", "episodes.jsonl"):
            assert (output / name).stat().st_size > 0
    assert (paths["preflight"] / "preflight_receipt.json").exists()
    calibration = json.loads((paths["dev_calibrate"] / "dev_calibration.json").read_text())
    assert "oracle_headroom" in calibration and set(calibration["arms"]) == set(ARMS)
    sealed = json.loads((paths["sealed_test"] / "summary.json").read_text())
    for level in ("valid_unseen", "train_sealed", "combined_confirmatory"):
        result = sealed[level]
        assert sum(result["paired_table"].values()) == (12 if level == "combined_confirmatory" else 6)
        assert 0 <= result["mcnemar_p_value"] <= 1
        assert len(result["paired_bootstrap_95_ci"]) == 2
        for arm in result["arms"].values():
            assert len(arm["six_dimensional_costs"]) == 6
            assert set(arm["task_types"]) == set(TASK_TYPES)


def test_cli_rejects_existing_output_and_missing_dependencies(manifest, tmp_path):
    output = tmp_path / "existing"
    output.mkdir()
    marker = output / "marker"
    marker.write_text("preserved")
    args = ["--stage", "preflight", "--data-manifest", str(manifest), "--output", str(output), "--smoke"]
    assert main(args) == 1 and marker.read_text() == "preserved"
    output = tmp_path / "missing"
    assert main(["--stage", "sealed_test", "--data-manifest", str(manifest), "--output", str(output), "--smoke"]) == 1
    status = json.loads((output / "status.json").read_text())
    assert status["status"] == "failed" and not status["gate_passed"]
    assert "--cost-rates" in status["error"]


def test_manifest_hash_mismatch_fails_closed(manifest, tmp_path):
    (tmp_path / "train_smoke.jsonl").write_text("tampered")
    output = tmp_path / "bad_hash"
    assert main(["--stage", "preflight", "--data-manifest", str(manifest), "--output", str(output), "--smoke"]) == 1
    assert "SHA-256" in json.loads((output / "status.json").read_text())["error"]


def test_cli_module_entrypoint(manifest, tmp_path):
    result = subprocess.run([sys.executable, "-m", "w2s.agentic.mve_runner", "--stage", "preflight",
                             "--data-manifest", str(manifest), "--output", str(tmp_path / "module"),
                             "--arms", "single_react,fixed_branch", "llm_dynamic", "--smoke"],
                            env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr


def test_tokenizer_legacy_template_compatibility():
    backend = AgenticModelBackend(smoke=True)
    backend.smoke = False
    calls = []
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            calls.append(kwargs)
            if "enable_thinking" in kwargs:
                raise TypeError("old tokenizer")
            return [1, 2, 3]
    backend.tokenizers["executor"] = Tokenizer()
    assert backend._tokens([], "executor") == [1, 2, 3]
    assert calls[0]["enable_thinking"] is False and "enable_thinking" not in calls[1]


def test_real_textworld_single_task_loading_and_private_won(monkeypatch):
    calls = []
    state = {"feedback": "You take the mug.", "admissible_commands": ["look"], "won": True, "moves": 1,
             "extra.goal": "Put a mug on table 1.", "expert_plan": ["hidden"]}
    class Environment:
        def seed(self, seed):
            calls.append(("seed", seed))
        def reset(self):
            return {**state, "won": False, "moves": 0}
        def step(self, action):
            return state, 1, True
        def close(self):
            pass
    def start(game_file, **kwargs):
        calls.append((game_file, kwargs))
        return Environment()
    monkeypatch.setitem(sys.modules, "textworld", SimpleNamespace(start=start, EnvInfos=lambda **kw: kw))
    name = "alfworld.agents.environment.alfred_tw_env"
    monkeypatch.setitem(sys.modules, name, SimpleNamespace(AlfredDemangler=object, AlfredInfos=object))
    adapter = AlfworldAdapter("one-game.tw-pddl", seed=7)
    adapter.reset()
    step = adapter.step("look")
    assert calls[0][0] == "one-game.tw-pddl"
    assert calls[0][1]["request_infos"]["won"] and calls[0][1]["request_infos"]["admissible_commands"]
    assert not hasattr(step, "won") and "expert_plan" not in asdict(step)
    branch = Branch("a", ["look"], adapter.records)
    adapter.mark_committed(branch)
    assert adapter.evaluate_committed(branch) == 1


@pytest.mark.parametrize("same_path,visible,expected_devices", [
    (True, "0,1", ["cuda:0"]), (False, "0", ["cuda:0", "cuda:0"]),
    (False, "3,5", ["cuda:0", "cuda:1"])])
def test_model_loading_bf16_sharing_and_device_placement(monkeypatch, tmp_path, same_path, visible, expected_devices):
    import torch
    import transformers
    loaded, placements, tokenizer_paths = [], [], []
    class Model:
        def to(self, device):
            placements.append(device)
            self.device = device
            return self
        def eval(self):
            return self
        def parameters(self):
            return iter([SimpleNamespace(device=self.device)])
    def load(path, **kwargs):
        loaded.append((path, kwargs))
        return Model()
    def tokenizer(path, **kwargs):
        tokenizer_paths.append((path, kwargs))
        return object()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch, "Generator", lambda **kwargs: SimpleNamespace(manual_seed=lambda seed: object()))
    monkeypatch.setattr(transformers.AutoModelForCausalLM, "from_pretrained", load)
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", tokenizer)
    executor = tmp_path / "executor"
    backend = AgenticModelBackend(executor, executor if same_path else tmp_path / "controller")
    assert placements == expected_devices
    assert (backend.models["executor"] is backend.models["controller"]) == same_path
    assert all(kw == {"local_files_only": True, "torch_dtype": torch.bfloat16,
                      "attn_implementation": "sdpa"} for _, kw in loaded)
    assert all(kw == {"local_files_only": True} for _, kw in tokenizer_paths)


def test_shared_kv_sampling_real_tiny_qwen3_without_downloads():
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(12)
    config = Qwen3Config(vocab_size=32, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                        num_attention_heads=2, num_key_value_heads=1, head_dim=16,
                        max_position_embeddings=128, eos_token_id=31, pad_token_id=0)
    model = Qwen3ForCausalLM(config).eval()
    backend = AgenticModelBackend(smoke=True)
    backend.models["executor"] = model
    backend.tokenizers["executor"] = SimpleNamespace(decode=lambda ids, **kw: " ".join(map(str, ids)))
    backend.generators["executor"] = torch.Generator().manual_seed(3)
    calls = []
    handle = model.register_forward_pre_hook(lambda _module, args, kwargs: calls.append(tuple(kwargs["input_ids"].shape)),
                                              with_kwargs=True)
    try:
        texts, tokens = backend._sample_hf([1, 2, 3, 4], 3, 5, .8, "executor")
    finally:
        handle.remove()
    assert len(texts) == len(tokens) == 3
    assert calls[0] == (1, 4)
    assert all(width == 1 for _, width in calls[1:])
    assert all(1 <= len(ids) <= 5 for ids in tokens)


def test_malformed_controller_json_is_charged_then_degrades(monkeypatch):
    from w2s.agentic.models import ProposalBatch
    backend = AgenticModelBackend(smoke=True)
    ledger = AgenticLedger(Budget(100, 36, 3))
    monkeypatch.setattr(backend, "sample_proposals", lambda *args, **kwargs:
                        ProposalBatch(('not valid json',), Cost(controller_prefill=1, controller_decode=4)))
    controller = MethodController("llm_dynamic", backend, ledger)
    assert controller.decide(view()).decision == "continue"
    assert ledger.total.controller_decode == 4
    assert any(e["category"] == "controller_parse_failure" for e in ledger.events)
    ledger.assert_conservation()


def test_frozen_configuration_tamper_is_rejected(manifest, tmp_path):
    preflight, seen, sealed = [tmp_path / name for name in ("pre", "seen", "sealed")]
    common = ["--data-manifest", str(manifest), "--smoke"]
    assert main(["--stage", "preflight", "--output", str(preflight), *common]) == 0
    rates = ["--cost-rates", str(preflight / "cost_rates.json")]
    assert main(["--stage", "seen_lock", "--output", str(seen), *common, *rates]) == 0
    lock_path = seen / "locked_b_star.json"
    locked = json.loads(lock_path.read_text())
    locked["config"]["max_resets"] = 100
    lock_path.write_text(json.dumps(locked))
    assert main(["--stage", "sealed_test", "--output", str(sealed), *common, *rates,
                 "--locked-config", str(lock_path)]) == 1
    status = json.loads((sealed / "status.json").read_text())
    assert "hash mismatch" in status["error"] and status["processed_episodes"] == 0


def test_invalid_backtrack_restores_last_productive_prefix():
    from w2s.agentic.models import ProposalBatch
    class InitiallyInvalid(AgenticModelBackend):
        def __init__(self):
            super().__init__(smoke=True)
            self.calls = 0
        def sample_proposals(self, messages, count, max_new_tokens=96, temperature=.8, *, role="executor"):
            self.calls += 1
            if self.calls <= 2:
                return ProposalBatch(("Action: teleport",), Cost(executor_prefill=1, executor_decode=2))
            return super().sample_proposals(messages, count, max_new_tokens, temperature, role=role)
    ledger = AgenticLedger(Budget(100, 36, 4))
    result = TreeRunner(AlfworldAdapter("synthetic://pick_and_place_simple/4", max_steps=12),
                        InitiallyInvalid(), "invalid_backtrack", ledger).run()
    assert ledger.total.invalid_steps >= 2
    assert result.k_eff and result.cost["spec_steps"] > 0
    assert any("INVALID" in b.actions for b in result.branches)
    assert any(b.actions and "INVALID" not in b.actions for b in result.branches)
    assert result.determinism_verified


def test_reset_replay_failure_charges_only_attempted_steps(monkeypatch):
    adapter = AlfworldAdapter("synthetic://pick_and_place_simple/1")
    ledger = AgenticLedger(Budget(100, 36, 3))
    runner = TreeRunner(adapter, AgenticModelBackend(smoke=True), "fixed_branch", ledger)
    root = runner._reset(adapter)
    first = runner._step(adapter, "open cabinet 1", "live")
    second = runner._step(adapter, "open cabinet 2", "live")
    prefix = runner._new_branch(adapter, ["open cabinet 1", "open cabinet 2"], [root, first, second])
    original_step = AlfworldAdapter.step
    def tampered_step(self, action):
        result = original_step(self, action)
        return replace(result, step_digest="0" * 64)
    monkeypatch.setattr(AlfworldAdapter, "step", tampered_step)
    with pytest.raises(DeterminismError):
        runner._restore(prefix)
    assert ledger.total.replay_steps == 1 and ledger.total.reset_calls == 2
    assert not ledger._pending
    ledger.assert_conservation()


def test_r4_empty_or_unmeasured_cost_rates_fail_closed(tmp_path):
    empty = tmp_path / "empty_rates.json"
    empty.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="schema mismatch"):
        CostRateTable.from_json(empty)
    analytical = tmp_path / "analytical.json"
    CostRateTable.analytical_fallback().to_json(analytical)
    with pytest.raises(ValueError, match="measured_gpu_seconds"):
        CostRateTable.from_json(analytical, require_measured=True)


def test_r6_zero_child_fork_budget_exhaustion_is_not_determinism_failure():
    ledger = AgenticLedger(Budget(100, 3, 3))
    adapter = AlfworldAdapter("synthetic://pick_and_place_simple/0", max_steps=12)
    result = TreeRunner(adapter, AgenticModelBackend(smoke=True), "fixed_branch", ledger).run()
    assert result.k_eff == [0]
    assert result.replay_checks == 0
    assert result.determinism_verified and result.ledger_conserved


def test_r8_r9_invalid_backtrack_recovers_when_failed_node_has_zero_valid_proposals():
    from w2s.agentic.models import ProposalBatch
    class FailedSuffixInvalid(AgenticModelBackend):
        def sample_proposals(self, messages, count, max_new_tokens=96, temperature=.8, *, role="executor"):
            node = json.loads(messages[-1]["content"])
            # At steps 1 and 2 on the initial stalled suffix, emit only invalid proposals (even if resampled).
            if node["t"] in (1, 2) and node["steps_since_progress"] >= 0 and "INVALID" in str(node["history_messages"]) or (node["t"] == 1 and count == 1):
                if node["steps_since_progress"] >= 1 or (node["t"] == 1 and count == 1):
                    return ProposalBatch(("Action: teleport",) * count, Cost(executor_prefill=1, executor_decode=2 * count))
            return super().sample_proposals(messages, count, max_new_tokens, temperature, role=role)
    ledger = AgenticLedger(Budget(100, 36, 4))
    result = TreeRunner(AlfworldAdapter("synthetic://pick_and_place_simple/4", max_steps=12),
                        FailedSuffixInvalid(smoke=True), "invalid_backtrack", ledger).run()
    assert result.k_eff == [2] and result.replay_checks == 2  # Forks once (2 children), never re-forks on cumulative invalid_count!


def test_r3_r10_cross_partition_leakage_and_b_star_tamper_fail_closed(manifest, tmp_path):
    pre, seen, sealed = tmp_path / "pre", tmp_path / "seen", tmp_path / "sealed"
    common = ["--data-manifest", str(manifest), "--smoke"]
    assert main(["--stage", "preflight", "--output", str(pre), *common]) == 0
    rates = ["--cost-rates", str(pre / "cost_rates.json")]
    assert main(["--stage", "seen_lock", "--output", str(seen), *common, *rates]) == 0
    lock_path = seen / "locked_b_star.json"
    locked = json.loads(lock_path.read_text(encoding="utf-8"))
    locked["selected_b_star"] = "single_react" if locked["selected_b_star"] != "single_react" else "entropy_branch"
    lock_path.write_text(json.dumps(locked), encoding="utf-8")
    assert main(["--stage", "sealed_test", "--output", str(sealed), *common, *rates, "--locked-config", str(lock_path)]) == 1
    assert "hash mismatch" in json.loads((sealed / "status.json").read_text(encoding="utf-8"))["error"]

    # Also verify cross-partition scene_group leakage between train_dev and train_sealed fails closed even when running preflight
    dev_rows = [json.loads(l) for l in (tmp_path / "train_dev.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sealed_rows = [json.loads(l) for l in (tmp_path / "train_sealed.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    sealed_rows[0]["scene_group"] = dev_rows[0]["scene_group"]
    raw_sealed = ("".join(json.dumps(r) + "\n" for r in sealed_rows)).encode("utf-8")
    (tmp_path / "train_sealed.jsonl").write_bytes(raw_sealed)
    doc = json.loads(manifest.read_text(encoding="utf-8"))
    doc["partitions"]["train_sealed"]["sha256"] = hashlib.sha256(raw_sealed).hexdigest()
    manifest.write_text(json.dumps(doc), encoding="utf-8")
    leak_out = tmp_path / "leak_check"
    assert main(["--stage", "preflight", "--output", str(leak_out), *common]) == 1
    assert "group leakage" in json.loads((leak_out / "status.json").read_text(encoding="utf-8"))["error"]
