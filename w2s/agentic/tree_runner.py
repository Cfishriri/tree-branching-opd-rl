"""Paid action-boundary expansion with reset/replay isolation and public selection."""
from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
import json
import time

from .controllers import ControlAction, MethodController, NonOracleSelector, project_candidate
from .env_adapter import ActionNormalizer, AlfworldAdapter, DeterminismError, NodeView, StepRecord, stable_digest
from .ledger import AgenticLedger, BudgetExceededError, Cost


@dataclass
class Branch:
    branch_id: str
    actions: list[str] = field(default_factory=list)
    steps: list[StepRecord] = field(default_factory=list)
    stop_reason: str = ""
    committed: bool = False
    y: int | None = None


@dataclass
class TreeResult:
    branches: list[Branch]
    chosen: Branch
    y_commit: int
    y_any: int
    cost: dict
    events: list[dict]
    determinism_verified: bool
    leakage_audit_passed: bool
    ledger_conserved: bool
    k_eff: list[int]
    replay_checks: int = 0


class TreeRunner:
    def __init__(self, adapter, policy, controller, ledger: AgenticLedger, config=None):
        self.adapter, self.policy, self.ledger = adapter, policy, ledger
        self.config = config or {}
        self.controller = (MethodController(controller, policy, ledger, self.config.get("trigger_config"))
                           if isinstance(controller, str) else controller)
        self.selector, self.normalizer = NonOracleSelector(), ActionNormalizer()
        self._envs, self.branches, self.k_eff = {}, [], []
        self._replay_checks = 0
        self._forked_prefixes = set()
        self._config_hash = stable_digest(self.config)

    def _reset(self, adapter):
        reservation = self.ledger.reserve("reset", Cost(reset_calls=1))
        started = time.perf_counter()
        try:
            step = adapter.reset()
        except Exception:
            self.ledger.release(reservation, Cost(reset_calls=1))
            raise
        self.ledger.release(reservation, Cost(reset_calls=1, restore_seconds=time.perf_counter() - started))
        return step

    def _step(self, adapter, action, category):
        worst = Cost(**{f"{category}_steps": 1}, invalid_steps=1, null_steps=1)
        reservation = self.ledger.reserve(category, worst)
        previous = adapter.records[-1]
        started = time.perf_counter()
        try:
            step = adapter.step(action)
        except Exception:
            self.ledger.release(reservation, worst)
            raise
        invalid = action not in previous.admissible or step.obs == "Nothing happens."
        null = invalid or step.obs == previous.obs or action in ("look", "inventory")
        actual = Cost(**{f"{category}_steps": 1}, invalid_steps=int(invalid), null_steps=int(null),
                      env_seconds=time.perf_counter() - started)
        self.ledger.release(reservation, actual)
        return step

    def _restore(self, prefix):
        # Reserve the entire restore atomically, before creating/resetting an environment.
        worst = Cost(reset_calls=1, replay_steps=len(prefix.actions))
        reservation = self.ledger.reserve("restore", worst)
        adapter = AlfworldAdapter(self.adapter.game_file, self.adapter.seed, self.adapter.max_steps)
        started = time.perf_counter()
        try:
            adapter.replay(prefix.actions, [s.digest for s in prefix.steps])
        except Exception:
            self.ledger.release(reservation, Cost(reset_calls=int(adapter._env is not None),
                                                 replay_steps=len(adapter.actions),
                                                 restore_seconds=time.perf_counter() - started))
            adapter.close()
            raise
        self.ledger.release(reservation, replace(worst, restore_seconds=time.perf_counter() - started))
        self._replay_checks += 1
        return adapter

    def _new_branch(self, adapter, actions=(), steps=()):
        identity = stable_digest([self.adapter.game_file, self.adapter.seed, list(actions), len(self.branches)])[:20]
        branch = Branch(identity, list(actions), list(steps))
        self.branches.append(branch)
        self._envs[identity] = adapter
        return branch

    def view(self, branch):
        remaining = self.ledger.remaining()
        history = [("user", branch.steps[0].obs)]
        for action, step in zip(branch.actions, branch.steps[1:]):
            history += [("assistant", action), ("user", step.obs)]
        candidate = project_candidate(branch)
        stalled = 0
        for action, step in reversed(list(zip(branch.actions, branch.steps[1:]))):
            if step.obs == "Nothing happens." or action in ("look", "inventory") or action.startswith("close "):
                stalled += 1
            else:
                break
        step = branch.steps[-1]
        return NodeView(len(branch.actions), self._envs[branch.branch_id].goal, step.obs, step.admissible,
                        tuple(history), stable_digest(history), remaining.compute_units_limit,
                        remaining.env_steps_limit, remaining.resets_limit, candidate.repeat_count,
                        candidate.invalid_count, stalled, self._config_hash)

    def expand(self, view, count=1):
        messages = self.policy.messages(view)
        cap = self.config.get("max_new_tokens", 96)
        worst = self.policy.worst_case(messages, count, cap)
        reservation = self.ledger.reserve("executor", worst)
        try:
            batch = self.policy.sample_proposals(messages, count, cap, self.config.get("temperature", 0.8))
        except Exception:
            self.ledger.release(reservation, worst)
            raise
        self.ledger.release(reservation, batch.cost)
        return batch.texts

    def commit(self, branch, action):
        step = self._step(self._envs[branch.branch_id], action, "live")
        branch.actions.append(action)
        branch.steps.append(step)
        return step

    def _advance(self, branch, action, category):
        step = self._step(self._envs[branch.branch_id], action, category)
        branch.actions.append(action)
        branch.steps.append(step)
        return step

    def speculate(self, prefix, action, horizon):
        adapter = self._restore(prefix)
        branch = self._new_branch(adapter, prefix.actions, prefix.steps)
        try:
            self._advance(branch, action, "spec")
            for _ in range(max(0, horizon - 1)):
                if branch.steps[-1].done or len(branch.actions) >= self.adapter.max_steps:
                    break
                if self.view(branch).steps_since_progress >= 3:
                    branch.stop_reason = "no_progress"
                    break
                texts = self.expand(self.view(branch), 1)
                parsed = self.normalizer.normalize(texts[0], branch.steps[-1].admissible)
                self._advance(branch, parsed.action if parsed.valid else "INVALID", "spec")
        except BudgetExceededError:
            branch.stop_reason = "budget_exhausted"
        if not branch.stop_reason:
            branch.stop_reason = "environment_done" if branch.steps[-1].done else "horizon"
        return branch

    def _verify_initial_prefix(self, branch):
        restored = self._restore(branch)
        restored.close()

    def _run_path(self, current, *, allow_fork=True):
        verified = False
        while not current.steps[-1].done and len(current.actions) < self.adapter.max_steps:
            try:
                view = self.view(current)
                count = self.controller.config["proposal_count"] if self.controller.needs_proposals(view) else 1
                proposals = self.expand(view, count)
                control = self.controller.decide(self.view(current), proposals)
                if control.decision == "stop":
                    current.stop_reason = "controller_stop"
                    break
                prefix = current
                backtracked = False
                if (allow_fork and self.controller.arm == "invalid_backtrack" and control.decision == "fork"
                        and self.ledger.remaining().resets_limit > 0
                        and (current.branch_id, len(current.actions)) not in self._forked_prefixes):
                    stalled = self.view(current).steps_since_progress
                    if stalled:
                        prefix = Branch(current.branch_id, current.actions[:-stalled], current.steps[:-stalled])
                        backtracked = True
                        source_view = self.view(prefix)
                        proposals = self.expand(source_view, max(control.k, 2))
                        candidates = self.normalizer.deduplicate(proposals, source_view.admissible)
                    else:
                        candidates = self.normalizer.deduplicate(proposals, view.admissible)
                else:
                    candidates = self.normalizer.deduplicate(proposals, view.admissible)
                    if control.decision == "fork" and len(candidates) < control.k:
                        proposals = self.expand(self.view(current), max(control.k, 2))
                        candidates = self.normalizer.deduplicate(proposals, view.admissible)
                min_candidates = 1 if backtracked else 2
                can_fork = (allow_fork and self.controller.arm != "live_only" and control.decision == "fork"
                            and len(candidates) >= min_candidates and self.ledger.remaining().resets_limit > 0
                            and (current.branch_id, len(current.actions)) not in self._forked_prefixes)
                if can_fork:
                    self._forked_prefixes.add((current.branch_id, len(current.actions)))
                    children = []
                    # Keep capacity for a continuation after lookahead, instead of blindly spending the pool.
                    for candidate in candidates[:control.k]:
                        remaining = self.ledger.remaining()
                        if remaining.resets_limit < 1 or remaining.env_steps_limit < len(prefix.actions) + 2:
                            break
                        horizon = min(control.horizon, max(1, (remaining.env_steps_limit - len(prefix.actions)) // 2))
                        children.append(self.speculate(prefix, candidate.action, horizon))
                    self.k_eff.append(len(children))
                    self.ledger.append_event({"category": "fork", "branch_id": current.branch_id,
                                              "t": view.t, "nominal_k": control.k, "K_eff": len(children),
                                              "horizon": control.horizon})
                    if children:
                        chosen = self.selector.select([project_candidate(b) for b in [current] + children])
                        if chosen:
                            current.stop_reason = "fork_prefix"
                        current = ([current] + children)[chosen]
                        if not current.steps[-1].done:
                            current.stop_reason = ""
                        # Lookahead is already paid execution; promote the selected simulator handle.
                        continue
                parsed = self.normalizer.normalize(proposals[0], current.steps[-1].admissible)
                self.commit(current, parsed.action if parsed.valid else "INVALID")
                if self.config.get("verify_replay") and not verified and self.controller.arm != "live_only":
                    self._verify_initial_prefix(current)
                    verified = True
                if self.view(current).steps_since_progress >= 4:
                    current.stop_reason = "no_progress"
                    break
            except BudgetExceededError:
                current.stop_reason = "budget_exhausted"
                break
        if not current.stop_reason:
            current.stop_reason = "environment_done" if current.steps[-1].done else "step_limit"
        return current

    def run(self, task=None):
        started = time.perf_counter()
        try:
            root = self._reset(self.adapter)
            current = self._new_branch(self.adapter, steps=[root])
            self._run_path(current)
            if self.controller.arm == "independent_retry":
                while self.ledger.remaining().resets_limit and self.ledger.remaining().env_steps_limit:
                    adapter = AlfworldAdapter(self.adapter.game_file, self.adapter.seed, self.adapter.max_steps)
                    try:
                        root = self._reset(adapter)
                    except Exception:
                        adapter.close()
                        raise
                    branch = self._new_branch(adapter, steps=[root])
                    self._run_path(branch, allow_fork=False)
                    if branch.stop_reason == "budget_exhausted":
                        break
            # This selector call must finish before any hidden outcome is requested.
            choice = self.selector.select([project_candidate(b) for b in self.branches])
            chosen = self.branches[choice]
            chosen.committed = True
            chosen_env = self._envs[chosen.branch_id]
            chosen_env.mark_committed(chosen)
            y_commit = chosen_env.evaluate_committed(chosen)
            # The diagnostic evaluator is opened only after the unique submission above.
            outcomes = []
            for branch in self.branches:
                adapter = self._envs[branch.branch_id]
                adapter.mark_committed(branch)
                branch.y = adapter.evaluate_explored()
                outcomes.append(branch.y)
            self.ledger.assert_conservation()
            if self.ledger._pending:
                raise AssertionError("Unsettled reservations")
            forbidden = {"done", "won", "reward", "score", "future", "state_id", "expert_plan"}
            leakage_passed = (not forbidden.intersection(f.name for f in fields(NodeView))
                              and not forbidden.intersection(f.name for f in fields(project_candidate(chosen)))
                              and not hasattr(self.view(chosen), "__dict__"))
            if not leakage_passed:
                raise AssertionError("Public view field leakage audit failed")
            if (self.config.get("verify_replay") and self._replay_checks == 0
                    and self.controller.arm != "live_only"
                    and self.ledger.remaining().resets_limit >= 1
                    and self.ledger.remaining().env_steps_limit >= len(current.actions)):
                self._verify_initial_prefix(current)
            det_ok = (self._replay_checks > 0 if (self.config.get("verify_replay") and self.controller.arm != "live_only")
                      else (not any(k > 0 for k in self.k_eff) or self._replay_checks > 0))
            self.ledger.append_event({"category": "submitted", "branch_id": chosen.branch_id,
                                      "Y_commit": y_commit, "Y_any": max(outcomes),
                                      "wall_seconds": time.perf_counter() - started})
            return TreeResult(self.branches, chosen, y_commit, max(outcomes), self.ledger.summary(),
                              self.ledger.events, det_ok,
                              leakage_passed, True, self.k_eff, self._replay_checks)
        finally:
            for adapter in {id(env): env for env in [self.adapter, *self._envs.values()]}.values():
                adapter.close()


@dataclass
class V2Branch(Branch):
    goal: str = ""
    status: str = "active"


@dataclass
class V2TreeResult(TreeResult):
    episode_stop_reason: str = ""
    local_end_reasons: list = field(default_factory=list)
    committed_stop_reason: str = ""
    public_success_E: int | None = None


class V2TreeRunner:
    """Full-budget search with one active interpreter and immutable sealed evaluation."""
    def __init__(self, adapter, policy, controller, ledger, config=None, *, adapter_factory=None):
        from .controllers import V2Controller, V2NonOracleSelector
        from .env_adapter import SealedEvaluator
        from .models import SamplingKeys
        from .world_memory import WorldMemory
        if adapter.protocol != "v2":
            raise ValueError("V2 runner requires explicit protocol=v2 adapter")
        self.adapter, self.policy, self.ledger = adapter, policy, ledger
        self.config = {"L": 50, "h": 12, "k": 2, "max_new_tokens": 96,
                       "public_success_verified": adapter._synthetic, **(config or {})}
        if (self.config["k"], self.config["h"], self.config["L"]) != (2, 12, 50):
            raise ValueError("V2 freezes k=2, h=12, L=50")
        if adapter.max_steps != 50:
            raise ValueError("V2 adapter must count exactly L=50 action calls")
        self.keys = SamplingKeys(self.config.get("task_id", adapter.game_file), self.config.get("seed", adapter.seed))
        self.controller = (V2Controller(controller, policy, ledger, self.keys)
                           if isinstance(controller, str) else controller)
        self.memory, self.evaluator = WorldMemory(), SealedEvaluator()
        self.selector = V2NonOracleSelector(self.memory, public_success_verified=self.config['public_success_verified'])
        self.normalizer, self.branches, self.local_end_reasons = ActionNormalizer(), [], []
        self.active, self.active_branch, self.success = None, None, None
        self.public_success_E, self.steps_since_restore, self.root_count = None, 0, 0
        self.factory = adapter_factory or (lambda: AlfworldAdapter(adapter.game_file, adapter.seed, 50,
            protocol="v2", max_active_envs=adapter.max_active_envs))

    def _new_branch(self, actions, steps, goal, *, parent=None):
        branch_id = stable_digest([self.keys.task, self.keys.seed, tuple(actions), len(self.branches)])[:20]
        branch = V2Branch(branch_id, list(actions), list(steps), goal=goal)
        self.branches.append(branch)
        self.memory.register(branch_id, steps[0], parent=parent.branch_id if parent else None)
        return branch

    def _reset(self, env):
        started, cpu_started = time.perf_counter(), time.process_time()
        try:
            return env.reset()
        finally:
            self.ledger.count("env_cpu_seconds", time.process_time()-cpu_started)
            self.ledger.charge("reset", Cost(reset_calls=1, restore_seconds=time.perf_counter()-started))
            self.ledger.metrics["peak_active_pddl_envs"] = max(self.ledger.metrics["peak_active_pddl_envs"], env.peak_active_envs)
            self.ledger.metrics["peak_pddl_library_mappings"] = max(self.ledger.metrics["peak_pddl_library_mappings"],
                                                                  env.pool_metrics()["pddl_library_mappings"])

    def _restart(self):
        if self.active is not None:
            raise RuntimeError("Scheduler must release its old interpreter before restarting")
        env = self.adapter if self.root_count == 0 else self.factory()
        self.active = env
        root = self._reset(env)
        branch = self._new_branch((), (root,), env.goal)
        self.active_branch, self.steps_since_restore = branch, 0
        self.root_count += 1
        self.ledger.append_event({"category": "restart_root", "branch_id": branch.branch_id, "E": self.ledger.E})
        return branch

    def _restore(self, branch):
        if self.active is not None:
            raise RuntimeError("Only one active V2 interpreter is needed")
        self.active = self.factory()
        root = self._reset(self.active)
        if root.digest != branch.steps[0].digest or self.active.goal != branch.goal:
            raise DeterminismError("Replay root mismatch")
        for i, action in enumerate(branch.actions):
            started, cpu_started = time.perf_counter(), time.process_time()
            try:
                record = self.active.step(action)
            finally:
                self.ledger.count("env_cpu_seconds", time.process_time()-cpu_started)
                self.ledger.charge("replay", Cost(replay_steps=1, restore_seconds=time.perf_counter()-started))
            if record.digest != branch.steps[i+1].digest:
                raise DeterminismError(f"Replay digest mismatch at step {i+1}")
        self.ledger.count("replay_checks")
        self.active_branch, self.steps_since_restore = branch, 0
        branch.status = "active"
        self.ledger.append_event({"category": "restore", "branch_id": branch.branch_id,
                                  "replay_steps": len(branch.actions), "E": self.ledger.E})

    def _seal(self, branch):
        if self.active_branch is not branch or tuple(self.active.actions) != tuple(branch.actions):
            raise RuntimeError("Seal must capture the exact currently owned branch")
        self.evaluator.capture(self.active.seal(branch.branch_id))

    def _release(self, branch, reason, status="closed"):
        self._seal(branch)
        branch.stop_reason, branch.status = reason, status
        if reason not in ("horizon", "fork_prefix", "exploration_exhausted", "public_success"):
            self.local_end_reasons.append(dict(branch_id=branch.branch_id, reason=reason, E=self.ledger.E))
        self.active.close()
        self.active, self.active_branch = None, None

    def _actor_messages(self, branch):
        from dataclasses import asdict
        view = self.memory.actor_view(branch, branch.goal)
        payload = asdict(view)
        payload.update(history_digest=stable_digest(view.history_messages), t=len(branch.actions))
        if self.controller.arm == "N_Y":
            payload["historical_discovery_map"] = [asdict(f) for _, f in sorted(self.memory.discoveries.items())]
        return [{"role": "system", "content":
            'Choose a legal household action. Return Thought: (at most 48 tokens), then Action: command.'},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)}]

    def _sample(self, branch, count=1, purpose="actor"):
        from .world_memory import prefix_hash
        if purpose == "actor" and not branch.actions and self.root_count > 1:
            purpose = "root_retry"
        key = self.keys.next(prefix_hash(branch.actions), purpose)
        batch = self.policy.sample_keyed(self._actor_messages(branch), count, key=key,
            max_new_tokens=self.config["max_new_tokens"], temperature=self.config.get("temperature", .8))
        self.ledger.charge("executor", batch.cost)
        self.ledger.count("actor_calls")
        if purpose in ("actor", "root_retry"):
            self.ledger.count("draft_count", count)
        self.ledger.append_event({"category": "sampling_key", "role": purpose, "key": key, "count": count})
        return batch.texts

    def _constrained(self, branch, difference):
        from .world_memory import prefix_hash
        key = self.keys.next(prefix_hash(branch.actions), "supplement")
        batch = self.policy.select_legal_action(self._actor_messages(branch), difference, key=key)
        self.ledger.charge("executor", batch.cost)
        self.ledger.count("actor_calls")
        self.ledger.count('constrained_forward_tokens', batch.forward_tokens)
        self.ledger.count('constrained_scored_action_tokens', batch.scored_action_tokens)
        self.ledger.count('constrained_forward_sequences', len(batch.token_ids) or 1)
        self.ledger.append_event({"category": "constrained_selection", "key": key,
            "legal_difference": tuple(difference), "forward_sequences": len(batch.token_ids) or 1})
        return batch.texts[0]

    def _step(self, branch, action, category="live"):
        if self.ledger.remaining <= 0 or self.active_branch is not branch:
            raise RuntimeError("No budget or interpreter ownership before exploration step")
        before = tuple(branch.actions)
        legal = action in branch.steps[-1].admissible
        started, cpu_started = time.perf_counter(), time.process_time()
        try:
            record = self.active.step(action)
        except Exception:
            self.ledger.charge(category, Cost(**{category+"_steps": 1}, env_seconds=time.perf_counter()-started))
            raise
        env_seconds, env_cpu_seconds = time.perf_counter()-started, time.process_time()-cpu_started
        memory_started = time.perf_counter()
        signals = self.memory.observe(branch.branch_id, before, action, record, normalized=legal)
        self.ledger.count('summary_seconds', time.perf_counter()-memory_started)
        self.ledger.charge(category, Cost(**{category+"_steps": 1},
            invalid_steps=int(not legal or record.obs.strip() == "Nothing happens."),
            null_steps=int(not signals.new_facts and not signals.milestone_progress),
            env_seconds=env_seconds))
        self.ledger.count("env_cpu_seconds", env_cpu_seconds)
        self.ledger.count("info_gathering_steps", int(signals.info_gathering))
        branch.actions.append(action)
        branch.steps.append(record)
        self.steps_since_restore += 1
        if record.raw_env_done and self.config["public_success_verified"]:
            self.success, self.public_success_E = branch, self.ledger.E
        return record

    def _local_reason(self, branch):
        record = branch.steps[-1]
        if self.success is branch:
            return "public_success"
        if record.raw_env_done:
            return "unverified_raw_terminal"
        if record.local_step_limit_reached:
            return "local_step_limit"
        if self.memory.branches[branch.branch_id].signals.end_path:
            return "public_cycle"
        return None

    def _suffix(self, branch, first_action, allowance):
        self.ledger.append_event({"category": "lookahead_start", "branch_id": branch.branch_id})
        for i in range(min(12, allowance)):
            action = first_action if i == 0 else self._sample(branch)[0]
            parsed = self.normalizer.normalize(action, branch.steps[-1].admissible)
            self._step(branch, parsed.action if parsed.valid else "INVALID", "spec")
            reason = self._local_reason(branch)
            if reason:
                self._release(branch, reason, "success" if self.success is branch else "closed")
                self.ledger.append_event({"category": "lookahead_end", "branch_id": branch.branch_id})
                return
        self._release(branch, "horizon", "suspended")
        self.ledger.append_event({"category": "lookahead_end", "branch_id": branch.branch_id})

    def _fork(self, prefix, proposals):
        from .models import controlled_exclusion
        expansion = controlled_exclusion(proposals[0], proposals[1:], prefix.steps[-1].admissible,
            lambda: self._sample(prefix, purpose="supplement")[0],
            lambda difference: self._constrained(prefix, difference), self.ledger,
            natural_only=self.controller.arm == "D3_O-natural")
        if len(expansion.actions) < 2:
            self.ledger.append_event({"category": "fork_not_expanded", "degenerated": expansion.degenerated,
                                      "natural_failed": expansion.natural_failed})
            return False
        # Parent is sealed before the first child consumes the existing interpreter.
        self._seal(prefix)
        prefix.stop_reason, prefix.status = "fork_prefix", "expanded"
        executed = 0
        for index, action in enumerate(expansion.actions):
            if self.ledger.remaining == 0 or self.success is not None:
                break
            if index:
                self._restore(prefix)
                prefix.status = "expanded"
            child = self._new_branch(prefix.actions, prefix.steps, prefix.goal, parent=prefix)
            self.active_branch = child
            # Reserve at least one E for the second child, unless the first publicly succeeds.
            allowance = self.ledger.remaining - (1 if index == 0 and self.ledger.remaining >= 2 else 0)
            self._suffix(child, action, min(12, allowance))
            executed += 1
        self.ledger.k_eff.append(executed)
        self.ledger.append_event({"category": "fork", "branch_id": prefix.branch_id, "K_eff": executed,
                                  "horizon": 12, "E": self.ledger.E})
        return True

    def _schedule(self):
        suspended = [branch for branch in self.branches if branch.status == "suspended"
                     and not branch.steps[-1].done and len(branch.actions) < 50]
        if suspended and self.controller.arm not in ("N_X", "N_Y", "D_no_fork"):
            current = suspended[self.selector.select(suspended)]
            self._restore(current)
            return current
        return self._restart()

    def run(self, task=None):
        from .controllers import v2_feasible, v2_review_gate
        from .v2_validation import audit_v2_whitelists
        audit_v2_whitelists()
        started = time.perf_counter()
        episode_reason = "engineering_error"
        try:
            current = self._restart()
            while self.ledger.remaining > 0 and self.success is None:
                signals = self.memory.branches[current.branch_id].signals
                review = not current.actions or v2_review_gate(self.ledger.E, signals)
                proposals = ()
                if self.controller.arm != "D3_1A" or not review:
                    proposals = self._sample(current, 4 if self.controller.arm == "H4" and review else 1)
                draft = self.normalizer.normalize(proposals[0], current.steps[-1].admissible) if proposals else None
                feasible = v2_feasible(self.controller.arm, self.ledger.remaining, self.steps_since_restore,
                                       legal_draft=draft.valid if draft else True)
                if review:
                    memory_started = time.perf_counter()
                    view = self.memory.control_view(current, current.goal, E_remaining=self.ledger.remaining,
                        L=50, frontier=[b for b in self.branches if b.status == "suspended"],
                        draft=draft.action if draft else None, feasible_actions=feasible)
                    self.ledger.count("summary_seconds", time.perf_counter()-memory_started)
                    archive = tuple((b.branch_id, b.goal, ((None, b.steps[0].obs),) +
                        tuple((a, s.obs) for a, s in zip(b.actions, b.steps[1:]))) for b in self.branches)
                    control = self.controller.decide(view, proposals, raw_archive=archive)
                else:
                    control = ControlAction()
                if control.decision not in feasible:
                    raise RuntimeError("Controller bypassed feasible_actions hard mask")
                if control.decision == "abandon_branch":
                    self.ledger.count("review_discarded", len(proposals))
                    self._release(current, "abandon_branch")
                    current = self._schedule()
                    continue
                if not proposals:
                    proposals = self._sample(current)
                if control.decision == "fork" and self._fork(current, proposals):
                    if self.success is None and self.ledger.remaining:
                        current = self._schedule()
                    continue
                parsed = self.normalizer.normalize(proposals[0], current.steps[-1].admissible)
                self._step(current, parsed.action if parsed.valid else "INVALID")
                reason = self._local_reason(current)
                if reason:
                    self._release(current, reason, "success" if self.success is current else "closed")
                    if self.success is None and self.ledger.remaining:
                        current = self._schedule()
            episode_reason = "public_success" if self.success is not None else "exploration_exhausted"
            if self.active is not None:
                self._release(self.active_branch, episode_reason, "success" if self.success else "suspended")
            chosen = self.success or self.branches[self.selector.select(self.branches)]
            chosen.committed = True
            self.evaluator.mark_committed(chosen)
            evaluation_started = time.perf_counter()
            y_commit = self.evaluator.evaluate_committed(chosen)
            for branch in self.branches:
                branch.y = self.evaluator.evaluate_explored(branch)
            self.ledger.count("evaluation_seconds", time.perf_counter()-evaluation_started)
            self.ledger.charge("system", Cost(wall_seconds=time.perf_counter()-started))
            self.ledger.metrics.update(self.policy.memory_metrics())
            self.ledger.assert_conservation()
            if self.success is None and self.ledger.E != self.ledger.E_limit:
                raise AssertionError("A failed V2 episode must exhaust E")
            self.ledger.append_event({"category": "submitted", "branch_id": chosen.branch_id,
                "episode_stop_reason": episode_reason, "committed_stop_reason": chosen.stop_reason})
            return V2TreeResult(self.branches, chosen, y_commit, max(b.y for b in self.branches),
                self.ledger.summary(), self.ledger.events, True, True, True, self.ledger.k_eff,
                self.ledger.metrics["replay_checks"], episode_reason, self.local_end_reasons,
                chosen.stop_reason, self.public_success_E)
        except Exception as error:
            self.ledger.append_event({"category": "fail_closed", "episode_stop_reason": episode_reason,
                                      "error_type": type(error).__name__, "E": self.ledger.E})
            raise
        finally:
            if self.active is not None:
                self.active.close()
                self.active = None
