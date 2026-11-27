import json
import hashlib, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import URLError
from microduck_lab.config import Config
from microduck_lab.connection import connect
from microduck_lab.executor import Executor
from microduck_lab.store import Store
from microduck_lab.coach import RunManager


def mock_probe(ready=True):
    return {
        "ready": ready,
        "errors": [] if ready else ["Missing package"],
        "python": "/srv/task/.venv/bin/python",
        "python_version": "3.12.14",
        "source_repo": "/srv/task/vendor/basketball-release",
        "checkpoint": "/srv/task/artifacts/basketball/checkpoint.pt",
        "assets": {"checkpoint": {"sha256": "a" * 64, "bytes": 10}},
        "source_hashes": {"src/test.py": "b" * 64},
        "packages": {"torch": "2.9.1"},
        "gpu_metadata_csv": "0, GPU-test, Test GPU, 49140, 0, 000",
        "home": "/home/test",
        "gpu_compute_started": False,
    }


class ConnectionTests(unittest.TestCase):
    def test_connect_registers_only_after_cpu_transport(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = Config.load(tmp)
            with (
                patch(
                    "microduck_lab.connection.ssh",
                    side_effect=[{"home": "/home/test"}, mock_probe()],
                ),
                patch("microduck_lab.connection.install_files"),
                patch(
                    "microduck_lab.connection.verify_transport",
                    return_value={"passed": True},
                ) as transport,
                patch("urllib.request.urlopen", side_effect=URLError("no local app")),
            ):
                result = connect(c, "my-gpu", root="/srv/task")
            self.assertTrue(result["connected"])
            self.assertFalse(result["gpu_compute_started"])
            transport.assert_called_once()
            new = Config.load(tmp)
            a = new.adapters[0]
            self.assertTrue(a["review_after_completion"])
            self.assertTrue(a["collect_artifacts"])
            self.assertEqual(a["gpus"], 1)
            self.assertEqual(
                a["parameters"]["properties"]["iterations"]["enum"], [5, 10, 20, 50]
            )
            self.assertEqual(new.connections[0]["status"], "connected_gpu_unverified")

    def test_preflight_failure_does_not_register(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = Config.load(tmp)
            with patch(
                "microduck_lab.connection.ssh",
                side_effect=[{"home": "/home/test"}, mock_probe(False)],
            ):
                with self.assertRaises(RuntimeError):
                    connect(c, "my-gpu", root="/srv/task")
            self.assertFalse((Path(tmp) / "config.json").exists())

    def test_transport_failure_does_not_register(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = Config.load(tmp)
            with (
                patch(
                    "microduck_lab.connection.ssh",
                    side_effect=[{"home": "/home/test"}, mock_probe()],
                ),
                patch("microduck_lab.connection.install_files"),
                patch(
                    "microduck_lab.connection.verify_transport",
                    side_effect=RuntimeError("transport unavailable"),
                ),
            ):
                with self.assertRaises(RuntimeError):
                    connect(c, "my-gpu", root="/srv/task")
            self.assertFalse((Path(tmp) / "config.json").exists())

    def test_invalid_gpu_rejected_before_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            with patch("microduck_lab.connection.ssh") as ssh:
                with self.assertRaises(ValueError):
                    connect(Config.load(tmp), "host", root="/srv/task", gpu="0; sh")
                ssh.assert_not_called()


class EvidenceDeliveryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.c = Config.load(self.tmp.name)
        self.s = Store(self.c.data_dir / "state.sqlite3")
        self.e = Executor(self.c, self.s)

    def tearDown(self):
        self.e.close()
        self.tmp.cleanup()

    def test_artifact_hash_and_containment(self):
        root = self.c.data_dir / "jobs" / "test"
        root.mkdir(parents=True)
        p = root / "checkpoint.pt"
        p.write_bytes(b"fixture-not-weights")
        a = {"transport": "local"}
        item = {
            "name": "checkpoint.pt",
            "bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        saved = self.e.collect_artifacts(a, "test", [item])
        self.assertEqual(saved[0], item)
        self.assertEqual(
            (self.c.data_dir / "artifacts/test/checkpoint.pt").read_bytes(),
            p.read_bytes(),
        )
        with self.assertRaises(ValueError):
            self.e.collect_artifacts(
                a, "test", [{**item, "name": "../../access.token"}]
            )

    def test_changed_artifact_is_rejected(self):
        root = self.c.data_dir / "jobs" / "test"
        root.mkdir(parents=True)
        (root / "result.txt").write_text("different")
        with self.assertRaises(ValueError):
            self.e.collect_artifacts(
                {"transport": "local"},
                "test",
                [{"name": "result.txt", "bytes": 9, "sha256": "0" * 64}],
            )

    def test_delivery_recovery_preserves_original_manifest_without_execution(self):
        import time

        self.e._adapters["test"] = {"transport": "local"}
        run = self.s.create_run(1, "coach", "cpu", "test")
        self.s.transition_run(run["id"], "queued", "failed")
        exp = self.s.create_experiment(
            run["id"],
            {
                "adapter_id": "test",
                "task_id": 1,
                "title": "test",
                "review_after_completion": True,
            },
            "a" * 64,
        )
        root = self.c.data_dir / "jobs" / exp["id"]
        root.mkdir(parents=True)
        data = b'{"verified":true}'
        (root / "metrics.json").write_bytes(data)
        (root / "progress.json").write_text('{"phase":"complete"}')
        output = {
            "status": "PASS",
            "artifacts": [
                {
                    "name": "metrics.json",
                    "bytes": len(data),
                    "sha256": hashlib.sha256(data).hexdigest(),
                },
                {"name": "progress.json", "bytes": 999, "sha256": "0" * 64},
            ],
        }
        raw = {"status": "completed", "exit_code": 0, "output": output}
        (root / "status.json").write_text(json.dumps(raw))
        previous = {
            **raw,
            "status": "failed",
            "artifact_error": "Artifact transfer failed: progress.json",
        }
        self.s.transition_experiment(exp["id"], "draft", "failed", result=previous)
        from unittest.mock import Mock

        import threading

        delivered = threading.Event()
        self.e.on_complete = Mock(side_effect=lambda _: delivered.set())
        with patch("microduck_lab.executor.subprocess.Popen") as launch:
            self.e.recover_artifacts(exp["id"])
            deadline = time.monotonic() + 5
            while (
                time.monotonic() < deadline
                and self.s.experiment(exp["id"])["status"] == "recovering"
            ):
                time.sleep(0.02)
            # A terminal database status precedes the asynchronous completion callback.
            self.assertTrue(delivered.wait(5), "Recovery callback did not finish")
            launch.assert_not_called()
        final = self.s.experiment(exp["id"])
        self.assertEqual(final["status"], "completed", final)
        self.assertEqual(final["result"]["output"]["artifacts"], output["artifacts"])
        self.assertEqual(
            final["result"]["artifact_recovery"]["excluded_volatile_files"],
            ["progress.json"],
        )
        self.assertEqual(len(final["result"]["local_artifacts"]), 1)
        self.e.on_complete.assert_called_once_with(exp["id"])

    def test_failed_gpu_process_cannot_be_relabelled_as_delivery_recovery(self):
        run = self.s.create_run(1, "coach", "cpu", "test")
        e = self.s.create_experiment(
            run["id"], {"task_id": 1, "title": "test"}, "a" * 64
        )
        self.s.transition_experiment(
            e["id"],
            "draft",
            "failed",
            result={
                "exit_code": 1,
                "artifact_error": "transfer",
                "output": {"status": "PASS"},
            },
        )
        with self.assertRaises(ValueError):
            self.e.recover_artifacts(e["id"])

    def test_automatic_review_claim_is_idempotent(self):
        manager = RunManager(self.c, self.s, self.e)
        try:
            run = self.s.create_run(1, "coach", "codex", "test")
            exp = self.s.create_experiment(
                run["id"], {"task_id": 1, "title": "test"}, "a" * 64
            )
            self.s.transition_experiment(
                exp["id"], "draft", "completed", result={"output": {"status": "PASS"}}
            )
            with patch.object(manager, "start", return_value={"id": "b" * 32}) as start:
                manager.review_completed_experiment(exp["id"])
                manager.review_completed_experiment(exp["id"])
                start.assert_called_once()
                self.assertIn("read_experiment", start.call_args.args[3])
            self.assertEqual(self.s.review(exp["id"])["run_id"], "b" * 32)
        finally:
            manager.close()
