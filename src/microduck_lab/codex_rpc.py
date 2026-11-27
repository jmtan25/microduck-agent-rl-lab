"""Version-negotiated stdio client for the installed official Codex app-server.

Authentication stays in Codex. No tokens, private endpoints or API keys are read.
The app only exposes its own bounded dynamic tools to a fresh ephemeral thread.
"""

from __future__ import annotations
import json, os, queue, subprocess, tempfile, threading, tomllib, re
from pathlib import Path


class CodexError(RuntimeError):
    pass


ISOLATION = {
    "approval_policy": "never",
    "web_search": "disabled",
    "skills.include_instructions": False,
    "memories.use_memories": False,
    "memories.generate_memories": False,
    "project_doc_max_bytes": 0,
    "include_apps_instructions": False,
    "include_environment_context": False,
    "include_collaboration_mode_instructions": False,
    "agents.enabled": False,
    "analytics.enabled": False,
    "notify": [],
    **{
        "features." + key: False
        for key in (
            "apps",
            "plugins",
            "remote_plugin",
            "shell_tool",
            "unified_exec",
            "apply_patch_freeform",
            "view_image",
            "browser_use",
            "browser_use_external",
            "in_app_browser",
            "image_generation",
            "multi_agent",
            "multi_agent_v2",
            "memories",
            "skill_search",
            "js_repl",
            "code_mode",
            "code_mode_only",
            "sleep_tool",
            "workspace_dependencies",
            "hooks",
            "tool_suggest",
            "request_permissions_tool",
            "shell_snapshot",
            "recommended_plugins",
            "agent_message_board",
        )
    },
    # Native dynamic tools require the host bridge even when shell tools are disabled.
    "features.code_mode_host": True,
    "features.computer_use": False,
    "features.goals": False,
    "features.skip_host_skill_discovery": True,
    "features.unbounded_connection_retries": False,
    "tools.update_plan.enabled": False,
    "tools.experimental_request_user_input.enabled": False,
}


class AppServer:
    def __init__(self, binary="codex", cwd=None):
        self.scratch = tempfile.TemporaryDirectory(prefix="microduck-coach-")
        self.pending = {}
        self.events = queue.Queue()
        self.counter = 0
        self.lock = threading.Lock()
        env = os.environ.copy()
        for key in (
            "OPENAI_API_KEY",
            "CODEX_API_KEY",
            "OPENAI_BASE_URL",
            "OPENAI_ORG_ID",
            "OPENAI_PROJECT_ID",
        ):
            env.pop(key, None)
        argv = [binary, "app-server", "--strict-config", "--listen", "stdio://"]
        for key, value in ISOLATION.items():
            argv += ["-c", key + "=" + json.dumps(value)]
        # App-server has no exec-only --ignore-user-config flag. Disable each
        # configured MCP server explicitly, without reading/logging its secrets.
        config_path = (
            Path(os.environ.get("CODEX_HOME", str(Path.home() / ".codex")))
            / "config.toml"
        )
        if config_path.exists():
            config = tomllib.loads(config_path.read_text())
            for name in config.get("mcp_servers", {}):
                if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
                    raise CodexError(
                        "Unsupported MCP identifier; cannot safely isolate this CLI configuration"
                    )
                argv += ["-c", "mcp_servers." + name + ".enabled=false"]
        self.stderr_file = tempfile.TemporaryFile(mode="w+t")
        try:
            self.proc = subprocess.Popen(
                argv,
                cwd=self.scratch.name,
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.stderr_file,
                text=True,
                bufsize=1,
                start_new_session=True,
            )
        except BaseException:
            self.stderr_file.close()
            self.scratch.cleanup()
            raise
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()
        try:
            self.request(
                "initialize",
                {
                    "clientInfo": {
                        "name": "microduck_agent_rl_lab",
                        "title": "MicroDuck Agent RL Lab",
                        "version": "0.3.0",
                    },
                    "capabilities": {"experimentalApi": True},
                },
                timeout=20,
            )
            self.notify("initialized", {})
        except BaseException as exc:
            self.stderr_file.seek(0)
            detail = self.stderr_file.read(2000)
            self.close()
            raise CodexError(str(exc) + " " + detail[-1500:]) from exc

    def _read(self):
        try:
            for line in self.proc.stdout:
                try:
                    obj = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if "id" in obj and "method" not in obj:
                    with self.lock:
                        q = self.pending.get(obj["id"])
                    if q:
                        q.put(obj)
                else:
                    self.events.put(obj)
        finally:
            with self.lock:
                waiters = list(self.pending.values())
            for q in waiters:
                q.put(
                    {
                        "error": {
                            "message": "Codex app-server exited; check installed CLI/version/login."
                        }
                    }
                )
            self.events.put({"method": "_process_exited", "params": {}})

    def send(self, obj):
        with self.lock:
            if self.proc.poll() is not None:
                raise CodexError("Codex app-server is not running")
            self.proc.stdin.write(json.dumps(obj, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()

    def request(self, method, params, timeout=30):
        with self.lock:
            self.counter += 1
            ident = self.counter
            q = queue.Queue()
            self.pending[ident] = q
        try:
            self.send({"id": ident, "method": method, "params": params})
            try:
                obj = q.get(timeout=timeout)
            except queue.Empty:
                raise CodexError("Codex request timed out: " + method)
            if "error" in obj:
                raise CodexError(
                    str(obj["error"].get("message", "Codex protocol error"))[:1500]
                )
            return obj.get("result", {})
        finally:
            with self.lock:
                self.pending.pop(ident, None)

    def notify(self, method, params):
        self.send({"method": method, "params": params})

    def reply(self, ident, result):
        self.send({"id": ident, "result": result})

    def subscription_status(self):
        account = self.request("account/read", {"refreshToken": False}).get("account")
        if not account or account.get("type") != "chatgpt":
            raise CodexError(
                "ChatGPT subscription login is required. API-key authentication is not allowed."
            )
        limits = self.request(
            "account/rateLimits/read",
            {"excludeResetCreditDetails": True, "supportsLunaReserve": False},
        )
        return normalize_limits(limits, account.get("planType"))

    def close(self):
        if getattr(self, "proc", None) and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=3)
        if getattr(self, "reader", None):
            self.reader.join(timeout=2)
        if getattr(self, "proc", None):
            for pipe in (self.proc.stdin, self.proc.stdout):
                if pipe:
                    pipe.close()
        if getattr(self, "stderr_file", None):
            self.stderr_file.close()
        if getattr(self, "scratch", None):
            self.scratch.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


def normalize_limits(raw, plan=None):
    bucket = (
        (raw.get("rateLimitsByLimitId") or {}).get("codex")
        or raw.get("rateLimits")
        or {}
    )
    windows = [
        bucket[k] for k in ("primary", "secondary") if isinstance(bucket.get(k), dict)
    ]
    weekly = [w for w in windows if w.get("windowDurationMins") == 10080]
    allowed = raw.get("ordinaryUsageAllowed") is True
    usable = (
        allowed
        and bool(weekly)
        and all(float(w.get("usedPercent", 100)) < 100 for w in windows)
    )
    return {
        "included_usage_allowed": allowed,
        "weekly_window_known": bool(weekly),
        "weekly_used_percent": weekly[0].get("usedPercent") if weekly else None,
        "resets_at": weekly[0].get("resetsAt") if weekly else None,
        "ready": usable,
        "plan": plan or bucket.get("planType"),
        # Only internal accounting uses this field; HTTP removes it.
        "_credit_balance": (bucket.get("credits") or {}).get("balance"),
        "billing_guard": "included-subscription preflight; no API-key, purchase, reset or model fallback",
    }
