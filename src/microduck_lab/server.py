"""Loopback-only HTTP API. Bearer capability + Host/Origin checks; no CORS."""

import hmac, json, mimetypes, re, fcntl
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from urllib.parse import urlsplit, parse_qs
from . import catalog, __version__
from .contracts import obj, string, TASK, validate
from .store import Store
from .executor import Executor
from .coach import RunManager
from .codex_rpc import CodexError


class Application:
    def __init__(self, config):
        self.config = config
        self.instance_lock = (config.data_dir / "server.lock").open("a+")
        try:
            fcntl.flock(self.instance_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.instance_lock.close()
            raise RuntimeError("Another app is using this data directory")
        self.store = Store(config.data_dir / "state.sqlite3")
        self.executor = Executor(config, self.store)
        self.manager = RunManager(config, self.store, self.executor)
        self.executor.on_complete = self.manager.review_completed_experiment

    def reload(self):
        from .config import Config

        fresh = Config.load(self.config.data_dir)
        if self.manager.controls:
            raise ValueError("A Coach is active; wait before reloading configuration")
        self.executor.reload_adapters(fresh.adapters)
        self.config.connections = fresh.connections
        self.config.assets = fresh.assets
        return {"reloaded": True, "adapter_count": len(fresh.adapters)}

    def close(self):
        self.manager.close()
        self.executor.close()
        self.instance_lock.close()


def make_server(config, port=8768):
    app = None

    class Handler(BaseHTTPRequestHandler):
        server_version = "MicroDuckLab/" + __version__

        def log_message(self, *_):
            pass  # do not log access tokens, goals or query strings

        def send(
            self,
            status,
            data,
            ctype="application/json; charset=utf-8",
            attachment=False,
        ):
            body = (
                json.dumps(data, ensure_ascii=False, allow_nan=False).encode()
                if ctype.startswith("application/json")
                else data
            )
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'self'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
            )
            if attachment:
                self.send_header(
                    "Content-Disposition",
                    'attachment; filename="microduck-report.json"',
                )
            self.end_headers()
            self.wfile.write(body)

        def check_origin(self):
            port = self.server.server_address[1]
            allowed = {f"127.0.0.1:{port}", f"localhost:{port}"}
            if self.headers.get("Host") not in allowed:
                raise PermissionError("Loopback Host required")
            origin = self.headers.get("Origin")
            if origin and origin not in {"http://" + h for h in allowed}:
                raise PermissionError("Cross-origin request rejected")
            if self.headers.get("Sec-Fetch-Site") == "cross-site":
                raise PermissionError("Cross-site request rejected")

        def auth(self):
            supplied = self.headers.get("Authorization", "")
            if not hmac.compare_digest(supplied, "Bearer " + config.token):
                raise PermissionError("Open the local launch URL to authenticate")

        def body(self):
            if self.headers.get("Content-Type", "").split(";")[0] != "application/json":
                raise ValueError("JSON content type required")
            try:
                n = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                raise ValueError("Invalid content length")
            if not 1 <= n <= 32768:
                raise ValueError("Request body must be 1–32768 bytes")
            d = json.loads(
                self.rfile.read(n),
                parse_constant=lambda _: (_ for _ in ()).throw(
                    ValueError("Non-finite JSON rejected")
                ),
            )
            if not isinstance(d, dict):
                raise ValueError("JSON object required")
            return d

        def do_GET(self):
            self.handle_request("GET")

        def do_POST(self):
            self.handle_request("POST")

        def do_OPTIONS(self):
            self.send(403, {"error": "No cross-origin API"})

        def handle_request(self, method):
            try:
                self.check_origin()
                u = urlsplit(self.path)
                path = u.path
                if path.startswith("/api/"):
                    self.auth()
                    if method == "GET":
                        return self.get_api(path, parse_qs(u.query))
                    return self.post_api(path, self.body())
                if method != "GET":
                    return self.send(405, {"error": "Method not allowed"})
                name = {
                    "/": "index.html",
                    "/app.js": "app.js",
                    "/app.css": "app.css",
                    "/icon.svg": "icon.svg",
                }.get(path)
                if not name:
                    return self.send(404, {"error": "Not found"})
                data = files("microduck_lab").joinpath("static", name).read_bytes()
                return self.send(
                    200,
                    data,
                    mimetypes.guess_type(name)[0] or "application/octet-stream",
                )
            except (CodexError, FileNotFoundError) as exc:
                self.send(
                    503, {"error": "Codex connection unavailable: " + str(exc)[:500]}
                )
            except PermissionError as exc:
                self.send(403, {"error": str(exc)})
            except (ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
                self.send(400, {"error": str(exc)[:500]})
            except Exception:
                self.send(
                    500,
                    {
                        "error": "Internal operation failed; inspect local configuration and task events"
                    },
                )

        def get_api(self, path, q):
            m = re.fullmatch(
                r"/api/experiments/([a-f0-9]{32})/artifacts/([0-9]+)", path
            )
            if m:
                exp = app.store.experiment(m[1])
                items = (
                    (exp.get("result") or {}).get("local_artifacts", []) if exp else []
                )
                index = int(m[2])
                if index >= len(items):
                    return self.send(404, {"error": "Unknown artifact"})
                root = (config.data_dir / "artifacts" / m[1]).resolve()
                p = (root / items[index]["name"]).resolve()
                if not p.is_relative_to(root) or not p.is_file():
                    return self.send(404, {"error": "Artifact unavailable"})
                return self.send(
                    200, p.read_bytes(), "application/octet-stream", attachment=True
                )

            profile_match = re.fullmatch(r"/api/tasks/([1-8])/profile", path)
            if profile_match:
                task_id = int(profile_match.group(1))
                if task_id == 1:
                    profile = {
                        "python": "/srv/microduck/basketball/.venv/bin/python",
                        "source_repo": "/srv/microduck/basketball/vendor/basketball-release",
                        "checkpoint": "/srv/microduck/basketball/artifacts/basketball/checkpoint.pt",
                    }
                else:
                    from .runtimes.task_recipes import profile_example

                    profile = profile_example(task_id)
                return self.send(200, profile)
            if path == "/api/cases/basketball-acceptance":
                return self.send(200, catalog.basketball_record())
            if path == "/api/status":
                return self.send(
                    200,
                    {
                        "version": __version__,
                        "workspace_configured": bool(config.workspace_root),
                        "model": config.model,
                        "effort": config.effort,
                        "adapter_count": len(config.adapters),
                        "scope": "local prototype; archived analysis + bounded Coach + approved adapters",
                    },
                )
            if path == "/api/tasks":
                return self.send(200, catalog.load("tasks"))
            if path == "/api/runs":
                return self.send(200, app.store.runs())
            if path == "/api/adapters":
                return self.send(
                    200, app.executor.adapters(int(q.get("task", ["1"])[0]))
                )
            m = re.fullmatch(r"/api/runs/([a-f0-9]{32})(?:/(events|report))?", path)
            if m:
                ident, sub = m.groups()
                run = app.store.run(ident)
                if not run:
                    return self.send(404, {"error": "Unknown run"})
                if sub == "events":
                    return self.send(
                        200,
                        app.store.events(ident, max(0, int(q.get("after", ["0"])[0]))),
                    )
                if sub == "report":
                    return self.send(
                        200,
                        {
                            "run": run,
                            "reviewed_experiments": app.store.reviewed_experiments(
                                ident
                            ),
                            "events": app.store.events(ident),
                            "experiments": [
                                {**e, "review": app.store.review(e["id"])}
                                for e in app.store.experiments(ident)
                            ],
                        },
                        attachment=True,
                    )
                return self.send(
                    200,
                    {
                        "run": run,
                        "reviewed_experiments": app.store.reviewed_experiments(ident),
                        "experiments": [
                            {**e, "review": app.store.review(e["id"])}
                            for e in app.store.experiments(ident)
                        ],
                    },
                )
            return self.send(404, {"error": "Not found"})

        def post_api(self, path, d):
            if path == "/api/config/reload":
                validate(d, obj({}))
                return self.send(200, app.reload())

            if path == "/api/cases/handoff96/recompute":
                validate(d, obj({}))
                return self.send(201, app.manager.recompute_handoff())
            if path == "/api/provider/check":
                validate(d, obj({}))
                return self.send(200, app.manager.check_provider())
            if path == "/api/runs":
                schema = obj(
                    {
                        "task_id": TASK,
                        "mode": {
                            "type": "string",
                            "enum": ["inspect", "diagnose", "coach"],
                        },
                        "provider": {"type": "string", "enum": ["cpu", "codex"]},
                        "goal": string(4000),
                        "parent_id": string(32),
                    },
                    ["task_id", "mode", "provider", "goal"],
                )
                validate(d, schema)
                return self.send(201, app.manager.start(**d))
            m = re.fullmatch(r"/api/runs/([a-f0-9]{32})/cancel", path)
            if m:
                validate(d, obj({}))
                app.manager.cancel(m[1])
                return self.send(200, {"requested": True})
            m = re.fullmatch(
                r"/api/experiments/([a-f0-9]{32})/(approve|reject|cancel|recover-artifacts)",
                path,
            )
            if m:
                ident, action = m.groups()
                if action == "approve":
                    validate(
                        d,
                        obj(
                            {
                                "sha": string(64),
                                "confirm": {"type": "boolean", "enum": [True]},
                            }
                        ),
                    )
                    result = app.executor.approve(ident, d["sha"])
                elif action == "recover-artifacts":
                    validate(d, obj({}))
                    result = app.executor.recover_artifacts(ident)
                else:
                    validate(d, obj({}))
                    result = (
                        app.executor.reject(ident)
                        if action == "reject"
                        else app.executor.cancel(ident)
                    )
                return self.send(200, result or {"requested": True})
            return self.send(404, {"error": "Not found"})

    server = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    server.daemon_threads = True
    try:
        app = Application(config)
    except Exception:
        server.server_close()
        raise
    server.app = app
    return server
