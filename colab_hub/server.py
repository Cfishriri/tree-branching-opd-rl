"""Loopback-only browser console; all mutations require same-origin JSON requests."""
import errno
import hashlib
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import socket
import webbrowser
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from . import colab_cli
from .ledger import AuthorizationError, LeaseConflict, LedgerError
from .web_control import WebControl
from .watcher import GPUWatcherManager
from .models import to_jsonable, validate_id


HTML = Path(__file__).with_name("dashboard.html").read_text(encoding="utf8")


def bootstrap_payload(ledger, task_id, alias=None, worker_id=None):
    task = ledger.get_task(task_id)
    repo = ledger.store.repo_id if ledger.store else "${HF_REPO_ID}"
    repo_type = ledger.store.repo_type if ledger.store else "${HF_REPO_TYPE}"
    account = ledger.get_account(alias) if alias else None
    args = ["--task-id", task.task_id]
    if account:
        args += ["--account-alias", account.alias]
    if worker_id:
        args += ["--worker-id", validate_id(worker_id)]
    script = ("import os, subprocess, sys\nfrom google.colab import userdata\n"
              f"cmd = [sys.executable, str(script.with_name('w2s_colab_bootstrap.py')), *{args!r}]\n"
              f"subprocess.run(cmd, env={{**runtime_env(), 'HF_REPO_ID': {repo!r}, "
              f"'HF_REPO_TYPE': {repo_type!r}, 'COLAB_ACCOUNT_TYPE': {account.type if account else '${ACCOUNT_TYPE}'!r}, "
              "'HF_TOKEN': userdata.get('HF_TOKEN')}, check=True)")
    return dict(task_id=task_id, authorized=task.authorized, args=dict(task_id=task_id, hf_repo_id=repo, hf_repo_type=repo_type,
                account_alias=alias, worker_id=worker_id), script=script, command="python scripts/w2s_colab_bootstrap.py "+" ".join(args))


def _unique_fields(items):
    result = dict(items)
    if len(result) != len(items):
        raise ValueError("duplicate key")
    return result


def _invalid_constant(value):
    raise ValueError("invalid JSON constant")


class _DashboardServer(ThreadingHTTPServer):
    # On Windows SO_REUSEADDR can create two listeners on the same address.
    allow_reuse_address = not hasattr(socket, "SO_EXCLUSIVEADDRUSE")
    allow_reuse_port = False

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def _instance_id(ledger):
    # Snapshot at startup: a running process does not reload edited files.
    digest = hashlib.sha256(str(ledger.path).encode())
    digest.update(HTML.encode())
    root = Path(__file__).parent
    for source in sorted([*root.glob("*.py"), *root.glob("adapters/*.py")]):
        digest.update(source.name.encode())
        digest.update(source.read_bytes())
    return digest.hexdigest()


def _same_dashboard(port, instance_id):
    conn = HTTPConnection("127.0.0.1", port, timeout=2)
    try:
        conn.request("HEAD", "/")
        with conn.getresponse() as response:
            return response.status == 200 and response.getheader("X-Colab-Hub-Instance") == instance_id
    except (HTTPException, OSError):
        return False
    finally:
        conn.close()


def make_handler(ledger, manager=None):
    manager = manager or GPUWatcherManager(ledger)
    control = WebControl(ledger, manager)
    routes = {"/api/v1/" + key: action for key, action in control.actions.items()}

    class Handler(BaseHTTPRequestHandler):
        instance_id = _instance_id(ledger)

        def log_message(self, fmt, *args):
            pass

        def do_HEAD(self):
            if not self._loopback() or self.path != "/":
                return self.send_error(403)
            self.send_response(200)
            self.send_header("X-Colab-Hub-Instance", self.instance_id)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()

        def reply(self, value, status=200, *, html=False):
            data = (value if html else json.dumps(to_jsonable(value), ensure_ascii=False, sort_keys=True, allow_nan=False)).encode()
            self.send_response(status)
            self.send_header("Content-Type", ("text/html" if html else "application/json")+"; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; "
                             "style-src 'unsafe-inline'; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _loopback(self):
            hosts = self.headers.get_all("Host", [])
            suffix = "" if self.server.server_port == 80 else f":{self.server.server_port}"
            return (self.client_address[0] == "127.0.0.1" and len(hosts) == 1 and
                    hosts[0].lower() in {h + suffix for h in ("127.0.0.1", "localhost")})

        def _drain(self):
            try:
                length = int(self.headers.get("Content-Length", 0))
                if 0 < length <= 8192:
                    self.rfile.read(length)
            except Exception:
                pass

        def do_POST(self):
            if (not self._loopback() or self.headers.get_all("Origin", []) != ["http://" + self.headers["Host"]]
                    or self.headers.get_all("Sec-Fetch-Site", []) != ["same-origin"]):
                self._drain()
                return self.reply({"error_code": "forbidden_origin"}, 403)
            if len(self.headers.get_all("Content-Type", [])) != 1 or self.headers.get_content_type() != "application/json":
                self._drain()
                return self.reply({"error_code": "json_required"}, 415)
            if self.path not in routes:
                self._drain()
                return self.reply({"error_code": "not_found"}, 404)
            try:
                length = int(self.headers.get("Content-Length", 0))
                if (not 0 < length <= 8192 or "Transfer-Encoding" in self.headers or
                        len(self.headers.get_all("Content-Length", [])) != 1):
                    raise ValueError
                body = json.loads(self.rfile.read(length).decode("utf8"), object_pairs_hook=_unique_fields,
                                  parse_constant=_invalid_constant)
                if not isinstance(body, dict):
                    raise ValueError
                return self.reply(routes[self.path](**body))
            except AuthorizationError:
                return self.reply({"error_code": "not_authorized"}, 403)
            except LeaseConflict:
                return self.reply({"error_code": "lease_conflict"}, 409)
            except (TypeError, ValueError, LedgerError, RecursionError):
                return self.reply({"error_code": "invalid_request"}, 400)
            except colab_cli.ColabError as exc:
                return self.reply({"error_code": exc.error_code}, 502)
            except Exception:
                return self.reply({"error_code": "sync_failed"}, 503)

        def do_GET(self):
            if not self._loopback():
                return self.reply({"error_code": "invalid_host"}, 403)
            parsed = urlparse(self.path)
            route = parsed.path.rstrip("/")
            try:
                if not route:
                    return self.reply(HTML, html=True)
                if route.startswith("/api/v1/bootstrap/"):
                    alias = parse_qs(parsed.query).get("account", [None])[0]
                    return self.reply(bootstrap_payload(ledger, route.rsplit("/", 1)[-1], alias))
                if route == "/api/v1/cli/watch":
                    return self.reply(dict(watchers=manager.snapshot(), warnings=ledger.cached_warnings()))
                if route == "/api/v1/status":
                    return self.reply(control.status())
                if route == "/api/v1/cli/launch":
                    return self.reply(dict(launches=control.launches(ledger.snapshot()["leases"].values())))
                if route in {"/api/v1/"+k for k in ("accounts", "tasks", "leases", "workers", "progress", "events")}:
                    key = route.rsplit("/", 1)[-1]
                    return self.reply({key: control.status()[key]})
                return self.reply({"error_code": "not_found"}, 404)
            except LedgerError:
                return self.reply({"error_code": "ledger_error"}, 404)
            except Exception:
                return self.reply({"error_code": "sync_failed"}, 503)
    return Handler


def serve(ledger, host="127.0.0.1", port=8765, *, open_browser=False):
    if host != "127.0.0.1":
        raise ValueError("dashboard requires 127.0.0.1")
    manager = GPUWatcherManager(ledger)
    handler = make_handler(ledger, manager)
    try:
        server = _DashboardServer((host, port), handler)
    except OSError as exc:
        busy = exc.errno == errno.EADDRINUSE or getattr(exc, "winerror", None) in (10048, 10013)
        if not open_browser or not busy:
            raise
        if not _same_dashboard(port, handler.instance_id):
            raise ValueError(f"端口 {port} 被旧版面板、其他账本或其他程序占用，未打开网页。"
                             "若为旧版 Fishlab，请确认没有正在等卡或派发的任务，关闭旧启动窗口后再双击。") from None
        webbrowser.open(f"http://127.0.0.1:{port}")
        return
    with server:
        try:
            if open_browser:
                webbrowser.open(f"http://127.0.0.1:{server.server_port}")
            server.serve_forever()
        finally:
            manager.close()
