"""Exercise remote bootstrap/status protocol on CPU, without a real SSH host.
This is a transport contract test, not validation of a deployed GPU server.
"""

import json, subprocess, sys, tempfile, time, unittest
from pathlib import Path
from microduck_lab.config import Config
from microduck_lab.store import Store
from microduck_lab.executor import Executor
from microduck_lab.contracts import obj


class LocalSSHEmulator(Executor):
    def __init__(self, *args):
        self.launch_count = 0
        self.lose_first_ack = False
        super().__init__(*args)

    def _ssh(self, a, code, payload, timeout=20):
        r = subprocess.run(
            [sys.executable, "-c", code],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        if r.returncode:
            raise RuntimeError(r.stderr)
        if "worker" in payload:
            self.launch_count += 1
            if self.lose_first_ack:
                raise RuntimeError("Simulated lost SSH launch acknowledgment")
        return json.loads(r.stdout)


class RemoteProtocolTests(unittest.TestCase):
    def test_lost_ack_is_reconciled_without_relaunch(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            fixture = p / "task with spaces.py"
            fixture.write_text(
                'import os,json,time\nfrom pathlib import Path\ntime.sleep(.2)\n(Path(os.environ["MICRODUCK_JOB_DIR"])/"result.json").write_text(json.dumps({"transport_fixture":True}))'
            )
            c = Config.load(p / "runtime")
            c.adapters = [
                {
                    "id": "remote-cpu",
                    "task_id": 6,
                    "title": "Remote contract CPU fixture",
                    "transport": "ssh",
                    "host": "test-only-alias",
                    "python": sys.executable,
                    "remote_root": str(p / "remote root"),
                    "cwd": str(p),
                    "argv": [sys.executable, str(fixture)],
                    "parameters": obj({}),
                    "max_seconds": 5,
                    "gpus": 0,
                }
            ]
            s = Store(p / "state.sqlite3")
            e = LocalSSHEmulator(c, s)
            e.lose_first_ack = True
            try:
                r = s.create_run(6, "coach", "cpu", "test")
                card = e.draft(
                    r["id"], "remote-cpu", {}, "q", "d", "stop after5 seconds", 5
                )
                e.approve(card["id"], card["sha"])
                until = time.monotonic() + 10
                while time.monotonic() < until:
                    final = s.experiment(card["id"])
                    if final["status"] == "completed":
                        break
                    time.sleep(0.1)
                self.assertEqual(final["status"], "completed", final)
                self.assertEqual(e.launch_count, 1)
                self.assertTrue(final["result"]["output"]["transport_fixture"])
            finally:
                e.close()

    def test_asset_registry_rejects_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            p.joinpath("config.json").write_text(
                json.dumps(
                    {
                        "assets": [
                            {
                                "task_id": 1,
                                "id": "bad",
                                "relative_path": "../auth.json",
                                "kind": "config",
                            }
                        ]
                    }
                )
            )
            with self.assertRaises(ValueError):
                Config.load(p)

    def test_asset_registry_hashes_without_loading_weights(self):
        from microduck_lab.tools import ToolService

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            p.joinpath("model.pt").write_bytes(b"not-a-pickle")
            runtime = p / "runtime"
            runtime.mkdir()
            runtime.joinpath("config.json").write_text(
                json.dumps(
                    {
                        "workspace_root": str(p),
                        "assets": [
                            {
                                "task_id": 1,
                                "id": "policy",
                                "relative_path": "model.pt",
                                "kind": "checkpoint",
                            }
                        ],
                    }
                )
            )
            c = Config.load(runtime)
            s = Store(runtime / "state.sqlite3")
            e = Executor(c, s)
            try:
                r = s.create_run(1, "inspect", "cpu", "test")
                t = ToolService(c, s, e)
                result = t.call("inspect_environment", {"task_id": 1}, r["id"])
                a = next(x for x in result["assets"] if x["id"] == "policy")
                self.assertEqual(a["status"], "present")
                self.assertEqual(a["bytes"], 12)
                self.assertEqual(len(a["sha256"]), 64)
            finally:
                e.close()
