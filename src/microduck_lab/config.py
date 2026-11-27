from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import json, os, secrets


@dataclass
class Config:
    data_dir: Path
    workspace_root: Path | None = None
    codex_binary: str = "codex"
    model: str = "gpt-6.2-astra"
    effort: str = "high"
    agent_timeout_seconds: int = 900
    adapters: list = field(default_factory=list)
    assets: list = field(default_factory=list)
    connections: list = field(default_factory=list)
    token: str = ""

    @classmethod
    def load(cls, data_dir=None, workspace=None):
        path = (
            Path(
                data_dir
                or os.environ.get(
                    "MICRODUCK_LAB_DATA",
                    str(Path.home() / ".local/share/microduck-agent-rl-lab"),
                )
            )
            .expanduser()
            .absolute()
        )
        path.mkdir(parents=True, exist_ok=True)
        try:
            path.chmod(0o700)
        except OSError:
            pass
        config_path = path / "config.json"
        d = json.loads(config_path.read_text()) if config_path.exists() else {}
        unknown = set(d) - {
            "workspace_root",
            "codex_binary",
            "model",
            "effort",
            "agent_timeout_seconds",
            "adapters",
            "assets",
            "connections",
        }
        if unknown:
            raise ValueError(
                "Unknown configuration keys: " + ", ".join(sorted(unknown))
            )
        configured_root = d.pop("workspace_root", None)
        raw_root = workspace or configured_root
        root = Path(raw_root).expanduser().resolve() if raw_root else None
        if root and not root.is_dir():
            raise ValueError("Configured workspace directory does not exist")
        token_file = path / "access.token"
        if not token_file.exists():
            fd = os.open(token_file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            with os.fdopen(fd, "w") as f:
                f.write(secrets.token_urlsafe(32))
        token = token_file.read_text().strip()
        if len(token) < 32:
            raise ValueError("Invalid local access token")
        conf = cls(path, root, token=token, **d)
        if (
            not isinstance(conf.model, str)
            or not conf.model.strip()
            or len(conf.model) > 200
            or any(c in conf.model for c in "\n\r\x00")
        ):
            raise ValueError("Configure a non-empty Codex model identifier")
        if conf.effort not in ("low", "medium", "high", "xhigh"):
            raise ValueError("Invalid reasoning effort")
        if not 30 <= conf.agent_timeout_seconds <= 7200:
            raise ValueError("Invalid technical timeout")
        for asset in conf.assets:
            if set(asset) != {"task_id", "id", "relative_path", "kind"}:
                raise ValueError("Invalid asset fields")
            if type(asset["task_id"]) is not int or asset["task_id"] not in range(1, 9):
                raise ValueError("Invalid asset task")
            if asset["kind"] not in (
                "checkpoint",
                "onnx",
                "notebook",
                "scene",
                "config",
            ):
                raise ValueError("Invalid asset kind")
            if (
                not isinstance(asset["id"], str)
                or not asset["id"]
                or len(asset["id"]) > 80
            ):
                raise ValueError("Invalid asset id")
            if (
                not isinstance(asset["relative_path"], str)
                or Path(asset["relative_path"]).is_absolute()
                or ".." in Path(asset["relative_path"]).parts
            ):
                raise ValueError("Asset path must stay relative to workspace")
        return conf

    def workspace_file(self, relative):
        if not self.workspace_root:
            return None
        p = (self.workspace_root / relative).resolve()
        if not p.is_relative_to(self.workspace_root):
            raise ValueError("Asset escapes configured workspace")
        return p
