"""CPU contracts for task adapters; no robotics or model execution."""

import json, os, tempfile, unittest
from pathlib import Path
from unittest.mock import patch
from microduck_lab.config import Config
from microduck_lab.executor import Executor
from microduck_lab.runtimes.task_recipes import (
    TASKS,
    defaults,
    profile_example,
    validate_profile,
)
from microduck_lab.runtimes.task_worker import plan, probe
from microduck_lab.task_connection import connect_task, write_profiles


class TaskRecipeTests(unittest.TestCase):
    def test_all_seven_tasks_have_executable_plans(self):
        for task in TASKS:
            profile = profile_example(task)
            for operation in TASKS[task]["operations"]:
                recipe = plan(
                    profile,
                    operation,
                    defaults(task, operation),
                    "/tmp/independent-job",
                    "/srv/runtime",
                )
                self.assertEqual(recipe["gpu_count"], 0 if task == 7 else 1)
                if operation == "train":
                    self.assertEqual(
                        [s["name"] for s in recipe["stages"]],
                        ["baseline", "training", "candidate"],
                    )
                    self.assertIn(
                        "/tmp/independent-job/training/candidate.onnx",
                        recipe["stages"][-1]["argv"],
                    )
                    self.assertNotIn(
                        "/tmp/independent-job/training/candidate.onnx",
                        recipe["stages"][0]["argv"],
                    )
                for stage in recipe["stages"]:
                    if "argv" in stage:
                        self.assertTrue(stage["argv"][0].startswith("/"))
                        self.assertFalse(
                            any("lab_eval_adapter" in x for x in stage["argv"])
                        )

    def test_no_unbounded_arguments_or_cross_task_operation(self):
        p = profile_example(3)
        for values in [
            {**defaults(3, "train"), "learning_rate": float("nan")},
            {**defaults(3, "train"), "command": "rm"},
            {**defaults(3, "train"), "iterations": 0},
        ]:
            with self.assertRaises(ValueError):
                plan(p, "train", values, "/tmp/job", "/runtime")
        with self.assertRaises(ValueError):
            plan(profile_example(7), "train", {}, "/tmp/job", "/runtime")
        with self.assertRaises(ValueError):
            validate_profile({**p, "source_repo": "relative/path"})
        with self.assertRaises(ValueError):
            validate_profile({**p, "argv": ["anything"]})

    def test_profiles_are_portable_and_do_not_overwrite(self):
        with tempfile.TemporaryDirectory() as temp:
            result = write_profiles(temp)
            self.assertEqual(len(result["profiles"]), 8)
            for path in result["profiles"]:
                self.assertEqual(Path(path).stat().st_mode & 0o777, 0o600)
                self.assertNotIn("/Users/", Path(path).read_text())
            with self.assertRaises(ValueError):
                write_profiles(temp)

    def test_probe_hashes_actual_dependencies_without_importing_torch(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            p = profile_example(2)
            p.update(
                python="/usr/bin/python3",
                playground_root=str(root / "playground"),
                onnx=str(root / "policy.onnx"),
            )
            for path in [
                root / "playground/src/config.py",
                root / "playground/scripts/gpu_inloop_video.py",
                root / "policy.onnx",
            ]:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("fixture")
            result = probe(p, check_packages=False)
            self.assertTrue(result["ready"], result)
            (root / "playground/src/config.py").write_text("changed")
            self.assertNotEqual(
                result["input_hashes"], probe(p, check_packages=False)["input_hashes"]
            )

    def test_custom_codex_model_is_not_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "config.json").write_text(
                json.dumps({"model": "another-supported-model"})
            )
            self.assertEqual(Config.load(temp).model, "another-supported-model")

    def test_each_task_registers_real_runtime_only_after_transport(self):
        for task in TASKS:
            with self.subTest(task=task), tempfile.TemporaryDirectory() as temp:
                config = Config.load(temp)
                calls = []

                def remote(host, python, code, payload=None, **kwargs):
                    if payload is None:
                        return {"home": "/home/example-user"}
                    return {
                        "ready": True,
                        "input_hashes": {"/srv/policy.onnx": "a" * 64},
                        "packages": {},
                        "errors": [],
                    }

                with (
                    patch("microduck_lab.task_connection.ssh", side_effect=remote),
                    patch(
                        "microduck_lab.task_connection.install_files",
                        side_effect=lambda *args: calls.append(args),
                    ),
                    patch(
                        "microduck_lab.task_connection.verify_transport",
                        return_value={"passed": True},
                    ),
                    patch("urllib.request.urlopen", side_effect=OSError("no local UI")),
                ):
                    result = connect_task(config, "example-gpu", profile_example(task))
                adapters = json.loads((Path(temp) / "config.json").read_text())[
                    "adapters"
                ]
                self.assertEqual(len(adapters), len(TASKS[task]["operations"]))
                self.assertFalse(result["gpu_compute_started"])
                for adapter in adapters:
                    Executor._validate_adapter(adapter)
                    self.assertEqual(adapter["task_id"], task)
                    self.assertTrue(adapter["argv"][1].endswith("/task_worker.py"))
                    self.assertTrue(adapter["collect_artifacts"])
                self.assertIn(
                    "binding.json",
                    calls[-2][2] if "binding.json" in calls[-2][2] else calls[-1][2],
                )

    def test_failed_preflight_does_not_register(self):
        with tempfile.TemporaryDirectory() as temp:
            c = Config.load(temp)
            with (
                patch(
                    "microduck_lab.task_connection.ssh",
                    side_effect=[
                        {"home": "/home/example-user"},
                        {"ready": False, "errors": ["missing model"]},
                    ],
                ),
                patch("microduck_lab.task_connection.install_files"),
                patch("microduck_lab.task_connection.verify_transport") as transport,
            ):
                with self.assertRaises(RuntimeError):
                    connect_task(c, "example-gpu", profile_example(3))
                transport.assert_not_called()
            self.assertFalse((Path(temp) / "config.json").exists())


if __name__ == "__main__":
    unittest.main()


class WorkerBoundaryTests(unittest.TestCase):
    def test_actual_child_process_result_is_collected_without_gpu(self):
        import sys, types, io, hashlib
        from microduck_lab.runtimes.task_worker import execute

        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            pg = root / "playground"
            (pg / "scripts").mkdir(parents=True)
            actor = root / "actor.onnx"
            actor.write_bytes(b"CPU contract fixture, not a policy")
            script = pg / "scripts/gpu_inloop_video.py"
            script.write_text(
                """import argparse,hashlib,json,os\nfrom pathlib import Path\np=argparse.ArgumentParser();p.add_argument('--output');p.add_argument('--onnx');p.add_argument('--steps',type=int);p.add_argument('--seed',type=int);p.add_argument('--task');p.add_argument('--physics-device');a=p.parse_args()\no=Path(a.output);o.write_bytes(b'CPU transport fixture, not a robot video')\no.with_suffix('.json').write_text(json.dumps({'fixture_only':True,'run_id':os.environ['MICRODUCK_VALIDATION_RUN_ID'],'onnx_sha256':hashlib.sha256(Path(a.onnx).read_bytes()).hexdigest(),'steps':a.steps,'seed':a.seed}))\n"""
            )
            p = profile_example(2)
            p.update(python=sys.executable, playground_root=str(pg), onnx=str(actor))
            binding = {
                "profile": p,
                "input_hashes": {},
                "runtime_hashes": {},
                "gpu": "auto",
                "lock_root": str(root / "locks"),
            }
            job = root / "new-job"
            job.mkdir()
            fake = types.SimpleNamespace(
                choose_gpu=lambda *_: ("cpu-contract-fixture", io.StringIO())
            )
            with (
                patch.dict(sys.modules, {"basketball_pipeline": fake}),
                patch.dict(os.environ, clear=False),
                patch(
                    "microduck_lab.runtimes.task_worker.probe",
                    return_value={"ready": True, "input_hashes": {}},
                ),
            ):
                execute(binding, "evaluate", defaults(2, "evaluate"), job)
            result = json.loads((job / "result.json").read_text())
            self.assertTrue(result["phases"]["evaluate"]["fixture_only"])
            self.assertEqual(result["phases"]["evaluate"]["seed"], 42)
            self.assertIn(
                "evaluate/result.json", [x["name"] for x in result["artifacts"]]
            )
            self.assertNotIn("progress.json", [x["name"] for x in result["artifacts"]])
            for item in result["artifacts"]:
                self.assertEqual(
                    hashlib.sha256((job / item["name"]).read_bytes()).hexdigest(),
                    item["sha256"],
                )

    def test_asset_change_rejected_before_gpu_selection(self):
        from microduck_lab.runtimes.task_worker import execute

        with tempfile.TemporaryDirectory() as temp:
            binding = {
                "profile": profile_example(2),
                "input_hashes": {"model": "a"},
                "runtime_hashes": {},
                "gpu": "auto",
                "lock_root": temp,
            }
            with patch(
                "microduck_lab.runtimes.task_worker.probe",
                return_value={"ready": True, "input_hashes": {"model": "b"}},
            ):
                with self.assertRaisesRegex(RuntimeError, "Input files changed"):
                    execute(binding, "evaluate", defaults(2, "evaluate"), Path(temp))
            self.assertFalse((Path(temp) / "recipe.json").exists())
