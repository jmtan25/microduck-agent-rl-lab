"""Create a private runtime config for testing approval, not robot performance."""

import argparse, json, sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--data-dir", required=True)
args = p.parse_args()
root = Path(args.data_dir).expanduser().absolute()
root.mkdir(parents=True, exist_ok=True)
config = root / "config.json"
if config.exists():
    raise SystemExit("Refusing to overwrite existing config; use a new data directory")
fixture = Path(__file__).absolute().parents[1] / "examples/cpu_fixture.py"
a = {
    "id": "cpu-transport-check",
    "task_id": 1,
    "title": "CPU执行器连通检查（不评测机器人）",
    "transport": "local",
    "argv": [sys.executable, str(fixture)],
    "cwd": str(fixture.parent),
    "parameters": {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    },
    "max_seconds": 30,
    "gpus": 0,
    "source_files": [str(fixture)],
    "result_contract": "kind=transport_fixture; never robot success",
}
config.write_text(json.dumps({"adapters": [a]}, ensure_ascii=False, indent=2))
config.chmod(0o600)
print("Created private CPU-fixture config. No commands were launched.")
