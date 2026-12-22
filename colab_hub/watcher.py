"""GPU requests shared by the local dashboard and standalone CLI."""
from datetime import datetime, timedelta, timezone
from http.client import HTTPConnection
from itertools import count
import json
from random import randint
from threading import Event, Lock, Thread
from time import monotonic

from . import colab_cli
from .ledger import _lock as file_lock
from .models import utc_now, validate_id

DEFAULT_GPUS = ("A100", "L4")
# Two attempts per round, with the A100 RAM choice alternating on each visit.
GPU_ROTATION = ((DEFAULT_GPUS, False), (("H100", "G4"), False),
                (DEFAULT_GPUS, True), (("H100", "G4"), False))
TEMPORARY = (502, 503, 504)


def _session_status(session):
    # An unmanaged web session or CPU is a reason to stop, not a usable CLI GPU.
    if session.get("orphan") or session["name"] == "?" or session.get("variant") != "GPU":
        return "online_only"
    return "allocated"


class GPUWatcherManager:
    def __init__(self, ledger, *, runner=None):
        self.ledger, self.runner = ledger, runner
        self._lock, self._states, self._running = Lock(), {}, {}

    def snapshot(self):
        with self._lock:
            return {k: dict(v) for k, v in self._states.items()}

    def _update(self, alias, **changes):
        with self._lock:
            self._states[alias].update(changes, updated_at=utc_now())

    def start(self, alias, gpus=None, interval_minutes=12, max_rounds=1, session_name=None, high_mem=None, rotate_gpus=False):
        if type(rotate_gpus) is not bool or (rotate_gpus and (gpus is not None or high_mem is not None)):
            raise ValueError("GPU rotation has its own models and memory settings")
        if rotate_gpus:
            gpus, high_mem = GPU_ROTATION[0]
        return self._start(alias, gpus, interval_minutes, max_rounds, session_name, high_mem,
                           background=True, rotate_gpus=rotate_gpus)

    def acquire(self, alias, *, gpus=None, session_name=None, high_mem=None):
        """One foreground round. Never return success based only on `colab new` stdout."""
        row = self._start(alias, gpus, 12, 1, session_name, high_mem, background=False)
        return dict(row, ok=row["status"] == "allocated")

    def _start(self, alias, gpus, interval_minutes, max_rounds, session_name, high_mem, *, background, rotate_gpus=False):
        validate_id(alias, "account alias")
        session_name = validate_id(session_name or f"hub_{alias}", "session")
        if high_mem is None:
            high_mem = gpus is None
        if gpus is None:
            gpus = DEFAULT_GPUS
        if (type(high_mem) is not bool or not isinstance(gpus, (list, tuple)) or not gpus or any(g not in colab_cli.GPUS for g in gpus)
                or len(set(gpus)) != len(gpus) or type(interval_minutes) is not int or not 3 <= interval_minutes <= 1440
                or type(max_rounds) is not int or max_rounds < 0):
            raise ValueError("invalid GPU order, interval (3–1440 minutes) or round count (0 = unlimited)")
        if self.ledger.get_account(alias).status != "active":
            raise ValueError("inactive account")
        stop = Event()
        row = dict(alias=alias, status="starting", round=0, max_rounds=max_rounds, gpus=tuple(gpus),
                   interval_minutes=interval_minutes, session_name=session_name, current_gpu=None, current_shape=None,
                   last_result=None, next_attempt_at=None, updated_at=utc_now(), high_mem=high_mem,
                   attempts=[], allocation_source=None, rotate_gpus=rotate_gpus)
        with self._lock:
            if alias in self._running:
                raise ValueError("watcher already running")
            self._states[alias] = row
            self._running[alias] = stop
            if background:
                Thread(target=self._run, args=(alias, stop, dict(row)), name=f"watch-{alias}", daemon=True).start()
                return dict(row)
        self._run(alias, stop, dict(row))
        return self.snapshot()[alias]

    def stop(self, alias):
        validate_id(alias, "account alias")
        with self._lock:
            if alias in self._running and self._states[alias]["status"] in {"starting", "checking", "requesting", "reconciling", "waiting"}:
                self._running[alias].set()
                self._states[alias].update(status="stopping", next_attempt_at=None)
            return dict(self._states.get(alias, dict(alias=alias, status="stopped")))

    def session_stopped(self, alias, session):
        with self._lock:
            row = self._states.get(alias)
            if row and row["status"] in ("allocated", "online_only") and row["session_name"] == session:
                row.update(status="stopped", last_result="stopped", allocation_source=None, updated_at=utc_now())

    def close(self):
        with self._lock:
            for event in self._running.values():
                event.set()

    def sessions_refreshed(self, alias, sessions):
        """A manual balance refresh can discover a browser allocation during the wait."""
        if not sessions:
            return
        with self._lock:
            row = self._states.get(alias)
            if not row or row["status"] not in ("waiting", "unconfirmed"):
                return
            if row["status"] == "waiting":
                self._running[alias].set()
            first = next((s for s in sessions if s["name"] == row["session_name"]), sessions[0])
            row.update(status=_session_status(first), current_gpu=first["hardware"], current_shape=first.get("shape"),
                       session_name=first["name"], last_result=_session_status(first), allocation_source="existing",
                       next_attempt_at=None, updated_at=utc_now())

    def _allocated(self, alias, sessions, source, expected):
        # The CLI stores the requested shape locally. Only the server list identifies the actual GPU.
        sessions = sorted(sessions, key=lambda s: (s["name"] != expected, s.get("orphan", False)))
        first = sessions[0]
        if source == "created" and first["name"] != expected:
            source = "reconciled"
        result = _session_status(first)
        try:
            self.ledger.update_account(alias, cli_active_sessions=sessions)
        except Exception:
            result = "allocated_sync_failed"  # allocation succeeded; never retry it
        self._update(alias, status=_session_status(first), current_gpu=first["hardware"], current_shape=first.get("shape"),
                     session_name=first["name"], last_result=result, allocation_source=source, next_attempt_at=None)

    def _attempt(self, alias, account, opts, gpu, attempts):
        # T4 is a standard-memory fallback unless explicitly selected as the first choice.
        high_mem = opts["high_mem"] and (gpu == "A100" or gpu == opts["gpus"][0] == "T4")
        self._update(alias, status="requesting", current_gpu=gpu, last_result=None)
        started = monotonic()
        try:
            result = colab_cli.provision(opts["session_name"], gpu=gpu, high_mem=high_mem,
                                         account=account, runner=self.runner)
            code = "ready" if result["ok"] else result["http_status"] or result["error_code"]
        except colab_cli.ColabError as exc:
            code = exc.http_status or exc.error_code
        attempts.append(dict(gpu=gpu, high_mem=high_mem, result=code, elapsed_seconds=round(monotonic()-started, 1)))
        self._update(alias, last_result=code, attempts=list(attempts))
        if code in (*TEMPORARY, 412, "ready", "colab_timeout", "allocation_unconfirmed"):
            # A READY line is not evidence of the requested hardware. Never issue a second
            # allocation after an uncertain result, even if list visibility is delayed.
            self._update(alias, status="reconciling")
            try:
                online = colab_cli.sessions(account=account, runner=self.runner)
            except colab_cli.ColabError:
                if code != "ready":
                    raise
                online = []
            if online:
                source = "created" if code == "ready" else "reconciled"
                self._allocated(alias, online, source, opts["session_name"])
                return "done"
            if code == "ready":
                self._update(alias, status="unconfirmed", current_gpu=None, last_result="allocation_unconfirmed")
                return "done"
            if code == 412:
                return "wait"
            if code in TEMPORARY:
                return "next"
        self._update(alias, status="failed")
        return "done"

    def _run(self, alias, stop, opts):
        try:
            # Share a per-account claim across CLI processes and the dashboard. Never hold
            # the ledger transaction lock over a network request or a wait interval.
            with file_lock(self.ledger.root / f"allocation-{alias}.state", timeout=0):
                self._watch(alias, stop, opts)
        except TimeoutError:
            self._update(alias, status="failed", last_result="allocation_busy", next_attempt_at=None)
        except Exception as exc:
            self._update(alias, status="failed", last_result=getattr(exc, "error_code", "watch_failed"), next_attempt_at=None)
        finally:
            with self._lock:
                del self._running[alias]

    def _watch(self, alias, stop, opts):
        for n in count(1):
            if stop.is_set():
                break
            account = self.ledger.get_account(alias)
            if account.status != "active":
                break
            if opts["rotate_gpus"]:
                opts["gpus"], opts["high_mem"] = GPU_ROTATION[(n-1) % len(GPU_ROTATION)]
            self._update(alias, status="checking", round=n, current_gpu=None, next_attempt_at=None,
                         last_result=None, attempts=[], gpus=opts["gpus"], high_mem=opts["high_mem"])
            online = colab_cli.sessions(account=account, runner=self.runner)
            if online:
                return self._allocated(alias, online, "existing", opts["session_name"])
            attempts = []
            for gpu in opts["gpus"]:
                if stop.is_set():
                    break
                action = self._attempt(alias, account, opts, gpu, attempts)
                if action == "done":
                    return
                if action == "wait":
                    break
            if stop.is_set():
                break
            if opts["max_rounds"] and n >= opts["max_rounds"]:
                return self._update(alias, status="exhausted", current_gpu=None)
            minutes = opts["interval_minutes"]
            delay = timedelta(seconds=randint(max(3, minutes-5)*60, min(1440, minutes+5)*60))
            self._update(alias, status="waiting", next_attempt_at=(datetime.now(timezone.utc)+delay).isoformat())
            if stop.wait(delay.total_seconds()):
                break
        with self._lock:
            if self._states[alias]["status"] not in ("allocated", "online_only"):
                self._states[alias].update(status="stopped", next_attempt_at=None, updated_at=utc_now())


def watch_request(action, port, payload):
    """The server owns all threads; CLI calls never leave this machine or follow redirects."""
    conn = HTTPConnection("127.0.0.1", port, timeout=60)
    path = "/api/v1/cli/watch"
    try:
        if action == "status":
            conn.request("GET", path)
        else:
            conn.request("POST", f"{path}/{action}", json.dumps(payload), {
                "Content-Type": "application/json", "Origin": f"http://127.0.0.1:{port}", "Sec-Fetch-Site": "same-origin"})
        response = conn.getresponse()
        data = json.loads(response.read())
        if response.status != 200:
            raise ValueError(data.get("error_code", "watch_request_failed"))
        return data
    except OSError:
        raise colab_cli.ColabError("dashboard_unavailable") from None
    finally:
        conn.close()
