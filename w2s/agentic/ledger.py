"""Atomic worst-case reservations and append-only accounting."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
import hashlib
import json
import math
from pathlib import Path
import threading
import time


class BudgetExceededError(RuntimeError):
    pass


@dataclass(frozen=True)
class CostRateTable:
    executor: dict = field(default_factory=lambda: {"prefill": 0.001, "cached": 0.0001, "decode": 0.01})
    controller: dict = field(default_factory=lambda: {"prefill": 0.004, "cached": 0.0004, "decode": 0.04})
    source: str = "analytical_fallback"
    peak_cuda_gib: float = 0.0
    peak_reserved_cuda_gib: float = 0.0
    measurements: tuple = ()

    def __post_init__(self):
        object.__setattr__(self, "measurements", tuple(self.measurements))
        for role in (self.executor, self.controller):
            if set(role) != {"prefill", "cached", "decode"}:
                raise ValueError("Each role requires prefill/cached/decode rates")
            if any(not math.isfinite(v) or v <= 0 for v in role.values()):
                raise ValueError("Cost rates must be positive and finite")

    @classmethod
    def analytical_fallback(cls):
        return cls()

    @classmethod
    def from_json(cls, path, *, require_measured=False):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("Cost rates file must contain a JSON object")
        required = {"executor", "controller", "source"}
        if not required <= set(data) or not set(data) <= set(cls.__dataclass_fields__):
            raise ValueError("Cost rates schema mismatch: missing required or unknown fields")
        if not isinstance(data["source"], str) or not data["source"]:
            raise ValueError("Cost rates source must be a non-empty string")
        for key in ("peak_cuda_gib", "peak_reserved_cuda_gib"):
            if key in data and (type(data[key]) not in (int, float) or not math.isfinite(data[key]) or data[key] < 0):
                raise ValueError(f"Invalid {key} in cost rates")
        if "measurements" in data:
            if not isinstance(data["measurements"], (list, tuple)):
                raise ValueError("Cost rates measurements must be a list")
            data = {**data, "measurements": tuple(data["measurements"])}
        table = cls(**data)
        if require_measured and (table.source != "measured_gpu_seconds" or not table.measurements):
            raise ValueError("Production stages require measured_gpu_seconds cost calibration")
        return table

    def to_json(self, path):
        Path(path).write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    def units(self, cost, role):
        rates = getattr(self, role)
        return sum(getattr(cost, f"{role}_{kind}") * rates[kind]
                   for kind in ("prefill", "cached", "decode"))


@dataclass(frozen=True)
class Budget:
    compute_units_limit: float = 120.0
    env_steps_limit: int = 160
    resets_limit: int = 4

    def __post_init__(self):
        if not math.isfinite(self.compute_units_limit) or self.compute_units_limit < 0:
            raise ValueError("Invalid compute limit")
        if any(not isinstance(v, int) or v < 0 for v in (self.env_steps_limit, self.resets_limit)):
            raise ValueError("Environment/reset limits must be nonnegative integers")


@dataclass
class Cost:
    executor_prefill: int = 0
    executor_cached: int = 0
    executor_decode: int = 0
    controller_prefill: int = 0
    controller_cached: int = 0
    controller_decode: int = 0
    executor_seconds: float = 0.0
    controller_seconds: float = 0.0
    live_steps: int = 0
    spec_steps: int = 0
    replay_steps: int = 0
    invalid_steps: int = 0
    null_steps: int = 0
    reset_calls: int = 0
    env_seconds: float = 0.0
    restore_seconds: float = 0.0
    wall_seconds: float = 0.0

    def __post_init__(self):
        if any(not math.isfinite(v) or v < 0 for v in asdict(self).values()):
            raise ValueError("Costs must be finite and nonnegative")
        for f in fields(self):
            if not f.name.endswith("seconds") and not isinstance(getattr(self, f.name), int):
                raise ValueError("Token and step counts must be integers")

    @property
    def env_steps(self):
        return self.live_steps + self.spec_steps + self.replay_steps

    def __add__(self, other):
        return Cost(**{f.name: getattr(self, f.name) + getattr(other, f.name) for f in fields(self)})


@dataclass
class Reservation:
    reservation_id: int
    stage: str
    cost: Cost
    released: bool = False


class AgenticLedger:
    def __init__(self, budget: Budget, cost_rates=None, budget_mode="all_in",
                 log_path=None, core_ledger=None, **identity):
        if budget_mode not in ("all_in", "actor_only"):
            raise ValueError("Unknown budget mode")
        self.budget, self.rates, self.budget_mode = budget, cost_rates or CostRateTable(), budget_mode
        self.log_path = Path(log_path) if log_path else None
        self.core_ledger = core_ledger
        self.identity = identity
        self.total = Cost()
        self.events = []
        self._pending = {}
        self._next_id = 0
        self._lock = threading.RLock()

    def compute_units(self, cost, all_in=False):
        units = self.rates.units(cost, "executor")
        if all_in or self.budget_mode == "all_in":
            units += self.rates.units(cost, "controller")
        return units

    def _usage(self):
        total = self.total
        for r in self._pending.values():
            total = total + r.cost
        return total

    def remaining(self):
        with self._lock:
            used = self._usage()
            return Budget(max(0.0, self.budget.compute_units_limit - self.compute_units(used)),
                          self.budget.env_steps_limit - used.env_steps,
                          self.budget.resets_limit - used.reset_calls)

    def reserve(self, stage, worst_case: Cost):
        # Copy caller-owned mutable objects so a reservation cannot change afterwards.
        worst_case = Cost(**asdict(worst_case))
        with self._lock:
            used = self._usage() + worst_case
            if (self.compute_units(used) > self.budget.compute_units_limit + 1e-10
                    or used.env_steps > self.budget.env_steps_limit
                    or used.reset_calls > self.budget.resets_limit):
                raise BudgetExceededError(f"Insufficient budget before {stage}")
            r = Reservation(self._next_id, stage, worst_case)
            self._next_id += 1
            self._pending[r.reservation_id] = r
            self.append_event({"category": "reserve", "stage": stage,
                               "reservation_id": r.reservation_id, "reserved": asdict(worst_case)})
            return r

    def release(self, reservation, actual=None):
        with self._lock:
            if self._pending.get(reservation.reservation_id) is not reservation or reservation.released:
                raise ValueError("Unknown or already settled reservation")
            actual = Cost() if actual is None else Cost(**asdict(actual))
            for f in fields(Cost):
                if not f.name.endswith("seconds") and getattr(actual, f.name) > getattr(reservation.cost, f.name):
                    raise BudgetExceededError(f"Actual {f.name} exceeds reservation")
            self.total = self.total + actual
            del self._pending[reservation.reservation_id]
            reservation.released = True
            if self.core_ledger is not None:
                self.core_ledger.charge(actual.executor_decode)
            self.append_event({"category": "charge", "stage": reservation.stage,
                               "reservation_id": reservation.reservation_id, "cost": asdict(actual)})

    def charge_env(self, category, steps=1, invalid=False, null=False, seconds=0.0):
        if category not in ("live", "spec", "replay"):
            raise ValueError("Unknown environment category")
        cost = Cost(**{f"{category}_steps": steps}, invalid_steps=steps if invalid else 0,
                    null_steps=steps if null else 0, env_seconds=seconds)
        self.release(self.reserve(category, cost), cost)

    def charge_model(self, stage, tokens, prefill=False, cached=False):
        role = "executor" if stage in ("executor", "actor") else stage
        kind = "cached" if cached else "prefill" if prefill else "decode"
        cost = Cost(**{f"{role}_{kind}": tokens})
        self.release(self.reserve(stage, cost), cost)

    def append_event(self, event):
        with self._lock:
            row = {**self.identity, "event_id": len(self.events), "ts": time.time(),
                   "visibility_layer": "execution", **event}
            payload = json.dumps(row, sort_keys=True, ensure_ascii=False, allow_nan=False)
            row["digest"] = hashlib.sha256(payload.encode()).hexdigest()
            if self.log_path:
                with self.log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            self.events.append(row)

    def assert_conservation(self):
        with self._lock:
            summed = Cost()
            for event in self.events:
                if event["category"] == "charge":
                    summed = summed + Cost(**event["cost"])
            if summed != self.total:
                raise AssertionError("Event ledger does not sum to total")
            used = self._usage()
            if (self.compute_units(used) > self.budget.compute_units_limit + 1e-10
                    or used.env_steps > self.budget.env_steps_limit
                    or used.reset_calls > self.budget.resets_limit):
                raise AssertionError("Ledger overspent")

    def summary(self):
        calls = {role: sum(e["category"] == "charge" and e.get("stage") == role for e in self.events)
                 for role in ("executor", "controller")}
        return {**asdict(self.total), "executor_calls": calls["executor"], "controller_calls": calls["controller"],
                "clone_calls": 0, "executor_compute_units": self.rates.units(self.total, "executor"),
                "controller_compute_units": self.rates.units(self.total, "controller"),
                "all_in_cost": self.compute_units(self.total, all_in=True),
                "charged_compute_units": self.compute_units(self.total),
                "env_steps": self.total.env_steps, "budget_mode": self.budget_mode}


class V2Ledger:
    """E is live+spec only; compute and restoration are disclosed, never E gates."""
    def __init__(self, E=160, *, audit_resets=0, log_path=None, **identity):
        if type(E) is not int or E < 1 or type(audit_resets) is not int or audit_resets < 0:
            raise ValueError("Invalid V2 exploration budget")
        self.E_limit, self.audit_resets = E, audit_resets
        self.total, self.events = Cost(), []
        self.log_path = Path(log_path) if log_path else None
        self.identity = identity
        self.metrics = dict(draft_count=0, review_discarded=0, natural_supplement_count=0,
            constrained_supplement_count=0, fork_degenerated=0, natural_fork_failed=0, natural_draft_invalid=0,
            constrained_forward_tokens=0, constrained_scored_action_tokens=0, constrained_forward_sequences=0,
            info_gathering_steps=0, actor_calls=0, controller_calls=0, controller_triggers=0,
            controller_parse_failures=0, continue_count=0, fork_count=0, abandon_branch_count=0,
            replay_checks=0, peak_active_pddl_envs=0, peak_pddl_library_mappings=0,
            peak_cuda_gib=0.0, peak_reserved_cuda_gib=0.0, env_cpu_seconds=0.0,
            summary_seconds=0.0, calibration_seconds=0.0, evaluation_seconds=0.0, training_seconds=0.0)
        self.k_eff = []

    @property
    def E(self):
        return self.total.live_steps + self.total.spec_steps

    @property
    def P(self):
        return self.total.replay_steps

    @property
    def remaining(self):
        return self.E_limit - self.E

    @property
    def R_guard(self):
        return self.E_limit + 1 + self.audit_resets

    def append_event(self, event):
        row = {**self.identity, "event_id": len(self.events), **event}
        row["digest"] = hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False,
                                                 allow_nan=False).encode()).hexdigest()
        self.events.append(row)
        if self.log_path:
            with self.log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    def charge(self, stage, cost):
        cost = Cost(**asdict(cost))
        total = self.total + cost
        if total.live_steps + total.spec_steps > self.E_limit or total.reset_calls >= self.R_guard:
            raise BudgetExceededError("V2 exploration/reset guard exceeded")
        self.total = total
        self.append_event({"category": "charge", "stage": stage, "cost": asdict(cost)})

    def count(self, key, amount=1):
        if key not in self.metrics or not math.isfinite(amount) or amount < 0:
            raise ValueError("Unknown metric or invalid increment: " + key)
        self.metrics[key] += amount

    def assert_conservation(self):
        summed = Cost()
        for event in self.events:
            if event["category"] == "charge":
                summed = summed + Cost(**event["cost"])
        if summed != self.total or self.E > self.E_limit or self.total.reset_calls >= self.R_guard:
            raise AssertionError("V2 ledger conservation failed")

    def summary(self):
        total, metrics = asdict(self.total), dict(self.metrics)
        actor = {key: value for key, value in total.items() if key.startswith("executor_")}
        actor.update({key: metrics[key] for key in ("draft_count", "review_discarded", "natural_supplement_count",
                     "constrained_supplement_count", "actor_calls", "fork_degenerated", "natural_fork_failed", "natural_draft_invalid",
                     "constrained_forward_tokens", "constrained_scored_action_tokens", "constrained_forward_sequences")})
        actor["K_eff"] = list(self.k_eff)
        controller = {key: value for key, value in total.items() if key.startswith("controller_")}
        controller.update({key: value for key, value in metrics.items() if key.startswith("controller_")})
        controller.update({key: metrics[key] for key in ("continue_count", "fork_count", "abandon_branch_count")})
        controller["parse_failure_rate"] = metrics["controller_parse_failures"] / max(1, metrics["controller_calls"])
        six = dict(interactions={key: total[key] for key in ("live_steps", "spec_steps", "invalid_steps", "null_steps")},
            restoration={key: total[key] for key in ("replay_steps", "reset_calls", "restore_seconds")},
            actor=actor, controller=controller,
            system={"wall_seconds": total["wall_seconds"], "env_seconds": total["env_seconds"],
                    **{key: value for key, value in metrics.items() if key.startswith("peak_") or key == "env_cpu_seconds"}},
            offline={key: metrics[key] for key in ("summary_seconds", "calibration_seconds", "evaluation_seconds", "training_seconds")})
        six["interactions"].update(E=self.E, info_gathering_steps=metrics["info_gathering_steps"])
        six["restoration"].update(P=self.P, R_guard=self.R_guard, audit_resets=self.audit_resets,
                                  replay_checks=metrics["replay_checks"])
        return {**total, **metrics, "E": self.E, "P": self.P, "E_limit": self.E_limit,
                "R_guard": self.R_guard, "K_eff": list(self.k_eff), "six_categories": six}
