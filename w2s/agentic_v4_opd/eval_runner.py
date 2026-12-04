"""Pure single-trajectory greedy student evaluation; no tree or teacher inputs."""
import time
from w2s.agentic.env_adapter import AlfworldAdapter
from w2s.agentic.data_manifest import TASK_TYPES
from .models import TokenLedger, greedy_action_step
from .protocol import Config
from .rollout import run_trajectory


def evaluate(model, tokenizer, tasks, *, cfg=Config(), env_factory=AlfworldAdapter, stop=None, actor=None):
    ledger = TokenLedger()
    started = time.perf_counter()
    results = []
    def greedy(public, event_id, key):
        if stop and stop():
            raise InterruptedError("STOP before greedy evaluation decision")
        return greedy_action_step(model, tokenizer, public, event_id, ledger, cfg)
    for index, task in enumerate(tasks):
        if stop and stop():
            raise InterruptedError("STOP before evaluation task")
        env = env_factory(task["game_file"], seed=cfg.data_seed, max_steps=cfg.L, protocol="v2", max_active_envs=1)
        try:
            trajectory = run_trajectory(env, env.reset(), [], actor or greedy, tokenizer, ledger,
                ("eval", index, task["task_id"]), cfg=cfg)
            results.append(dict(task_id=task["task_id"], task_type=task["task_type"], won=trajectory.won,
                raw_done=trajectory.raw_done, L_stop=trajectory.L_stop, steps=trajectory.steps,
                resp_tokens=sum(len(e.draw.raw_token_ids) for e in trajectory.events),
                action_tokens=sum(sum(e.draw.action_mask) for e in trajectory.events),
                invalid_actions=sum(e.executed_action not in e.public["admissible"] or
                    "nothing happens" in e.after_record.obs.lower() for e in trajectory.events),
                truncations=sum(e.draw.truncated for e in trajectory.events)))
        finally:
            env.close()
    by_type = {}
    for task_type in TASK_TYPES:
        rows = [r for r in results if r["task_type"] == task_type]
        by_type[task_type] = dict(count=len(rows), success_rate=sum(r["won"] for r in rows) / len(rows) if rows else None)
    costs = ledger.snapshot()
    costs["eval_gen_tokens"] = costs.pop("train_gen_tokens")
    return dict(count=len(results), success_rate=sum(r["won"] for r in results) / len(results) if results else None,
        tasks=results, by_task_type=by_type, elapsed_seconds=time.perf_counter()-started,
        costs=costs, evaluation="pure_student_greedy_success@1", retries=0)
