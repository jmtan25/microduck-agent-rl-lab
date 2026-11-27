import json, math, sys, tempfile, threading, time, unittest, urllib.request, urllib.error
from unittest.mock import patch
from pathlib import Path
from microduck_lab import catalog
from microduck_lab.config import Config
from microduck_lab.store import Store
from microduck_lab.executor import Executor
from microduck_lab.coach import RunManager
from microduck_lab.contracts import obj, validate
from microduck_lab.codex_rpc import normalize_limits
from microduck_lab.server import make_server


def wait_for(fn, timeout=10):
    until = time.monotonic() + timeout
    while time.monotonic() < until:
        result = fn()
        if result:
            return result
        time.sleep(0.05)
    raise AssertionError("Timed out waiting for test condition")


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.c = Config.load(self.root / "runtime")
        self.s = Store(self.c.data_dir / "state.sqlite3")

    def tearDown(self):
        self.tmp.cleanup()


class EvidenceTests(unittest.TestCase):
    def test_archived_denominators_and_repeat_separation(self):
        a = catalog.analyze("handoff96")
        self.assertEqual(
            [a["totals"][m]["successes"] for m in ["parent", "C", "P"]], [103, 95, 114]
        )
        self.assertEqual(a["totals"]["P"]["trials"], 256)
        self.assertEqual(sum(r["trials"] for r in a["batches"]), 960)
        self.assertAlmostEqual(a["comparisons"]["P-C"]["mean_pp"], 7.421875)
        lo, hi = a["comparisons"]["P-C"]["ci95_pp"]
        self.assertLess(lo, 0)
        self.assertAlmostEqual(hi, 23.325687, places=5)
        self.assertEqual(a["repeats"]["P"]["change_pp"], -9.375)
        self.assertFalse(a["new_robot_evaluation"])

    def test_eight_task_contracts_and_honest_archives(self):
        tasks = catalog.load("tasks")
        self.assertEqual(len(tasks), 8)
        self.assertEqual(len(set(t["id"] for t in tasks)), 8)
        for t in tasks:
            self.assertTrue(t["knowledge"])
            self.assertTrue(catalog.cases(t["id"]))
            self.assertFalse(t["capabilities"]["unified_multi_task_policy"])
        self.assertEqual(
            catalog.analyze("task-8-archive")["kind"], "notebook_inventory"
        )

    def test_unknown_evidence(self):
        with self.assertRaises(ValueError):
            catalog.analyze("../../auth.json")


class ConfigTests(Base):
    def test_explicit_workspace_overrides_saved_workspace(self):
        (self.c.data_dir / "config.json").write_text(
            json.dumps({"workspace_root": str(self.root)})
        )
        c = Config.load(self.c.data_dir, workspace=str(self.root))
        self.assertEqual(c.workspace_root, self.root.resolve())

    def test_token_persistence_and_private_permissions(self):
        self.assertEqual(self.c.token, Config.load(self.c.data_dir).token)
        self.assertEqual(
            (self.c.data_dir / "access.token").stat().st_mode & 0o777, 0o600
        )

    def test_workspace_escape_rejected(self):
        self.c.workspace_root = self.root
        with self.assertRaises(ValueError):
            self.c.workspace_file("../auth.json")

    def test_nonfinite_and_extra_parameters(self):
        schema = obj({"x": {"type": "number", "minimum": 0, "maximum": 2}})
        for d in [{"x": math.nan}, {"x": True}, {"x": 1, "shell": "anything"}]:
            with self.assertRaises(ValueError):
                validate(d, schema)

    def test_quota_fail_closed(self):
        limits = {
            "rateLimits": {
                "primary": {"windowDurationMins": 300, "usedPercent": 10},
                "secondary": {"windowDurationMins": 10080, "usedPercent": 20},
            },
            "ordinaryUsageAllowed": True,
        }
        self.assertTrue(normalize_limits(limits)["ready"])
        limits["ordinaryUsageAllowed"] = None
        self.assertFalse(normalize_limits(limits)["ready"])
        limits["ordinaryUsageAllowed"] = True
        limits["rateLimits"]["secondary"]["usedPercent"] = 100
        self.assertFalse(normalize_limits(limits)["ready"])


class RuntimeTests(Base):
    def setUp(self):
        super().setUp()
        self.e = Executor(self.c, self.s)
        self.m = RunManager(self.c, self.s, self.e)

    def tearDown(self):
        self.m.close()
        self.e.close()
        super().tearDown()

    def test_cpu_all_tasks_produce_persisted_reports(self):
        for task in range(1, 9):
            r = self.m.start(task, "inspect", "cpu", "检查已有材料")
            final = wait_for(
                lambda: (
                    self.s.run(r["id"])
                    if self.s.run(r["id"])["status"] not in ("running", "queued")
                    else None
                )
            )
            self.assertEqual(final["status"], "completed", final["error"])
            self.assertEqual(final["report"]["run_scope"], "cpu_analysis")
            self.assertFalse(final["report"]["new_training_in_this_run"])
            self.assertTrue(self.s.events(r["id"]))

    def test_provider_check_does_not_claim_model_access(self):
        with patch("microduck_lab.coach.AppServer") as app:
            app.return_value.__enter__.return_value.subscription_status.return_value = {
                "ready": True
            }
            result = self.m.check_provider()
        self.assertTrue(result["ready"])
        self.assertFalse(result["model_verified"])
        self.assertEqual(result["check_scope"], "subscription_quota_only")

    def test_task_scoping_and_no_approval_tool(self):
        r = self.s.create_run(6, "coach", "cpu", "check")
        for name, args in [
            ("approve_experiment", {}),
            ("inspect_task", {"task_id": 1}),
            ("analyze_evidence", {"case_id": "basketball-coach-pilot"}),
        ]:
            with self.assertRaises(ValueError):
                self.m.tools.call(name, args, r["id"])

    def test_drafting_requires_registered_adapter(self):
        r = self.s.create_run(6, "coach", "cpu", "check")
        with self.assertRaises(ValueError):
            self.e.draft(r["id"], "missing", {}, "q", "d", "s", 1)

    def test_restart_marks_only_active_analysis_interrupted(self):
        r = self.s.create_run(1, "inspect", "cpu", "check")
        self.s.recover_runs()
        self.assertEqual(self.s.run(r["id"])["status"], "interrupted")

    def test_compare_and_set_transition(self):
        r = self.s.create_run(1, "inspect", "cpu", "check")
        self.assertTrue(self.s.transition_run(r["id"], "queued", "running"))
        self.assertFalse(self.s.transition_run(r["id"], "queued", "running"))


class ExecutionTests(Base):
    def setUp(self):
        super().setUp()
        self.fixture = self.root / "fixture.py"
        self.fixture.write_text(
            'import json,os,sys,time\nfrom pathlib import Path\ntime.sleep(float(sys.argv[1]))\n(Path(os.environ["MICRODUCK_JOB_DIR"])/"result.json").write_text(json.dumps({"fixture_only":True,"new_robot_evaluation":False}))\n'
        )
        self.a = {
            "id": "cpu-fixture",
            "task_id": 6,
            "title": "CPU transport fixture",
            "transport": "local",
            "argv": [sys.executable, str(self.fixture), "{delay}"],
            "cwd": str(self.root),
            "parameters": obj(
                {"delay": {"type": "number", "minimum": 0, "maximum": 10}}
            ),
            "max_seconds": 10,
            "gpus": 0,
            "source_files": [str(self.fixture)],
        }
        self.c.adapters = [self.a]
        self.e = Executor(self.c, self.s)
        self.r = self.s.create_run(6, "coach", "cpu", "test")

    def tearDown(self):
        self.e.close()
        super().tearDown()

    def card(self, delay=0, seconds=5):
        return self.e.draft(
            self.r["id"],
            "cpu-fixture",
            {"delay": delay},
            "Transport test only",
            "Check supervisor",
            "Stop at deadline",
            seconds,
        )

    def complete(self, ident):
        return wait_for(
            lambda: (
                self.s.experiment(ident)
                if self.s.experiment(ident)["status"]
                not in ("draft", "launching", "running", "unknown")
                else None
            )
        )

    def test_no_execution_before_approval_and_duplicate_prevention(self):
        e = self.card()
        self.assertFalse((self.c.data_dir / "jobs").exists())
        with self.assertRaises(ValueError):
            self.e.approve(e["id"], "wrong")
        self.e.approve(e["id"], e["sha"])
        with self.assertRaises(ValueError):
            self.e.approve(e["id"], e["sha"])
        final = self.complete(e["id"])
        self.assertEqual(final["status"], "completed")
        self.assertTrue(final["result"]["output"]["fixture_only"])

    def test_deadline_is_enforced_by_separate_worker(self):
        e = self.card(delay=6, seconds=1)
        self.e.approve(e["id"], e["sha"])
        final = self.complete(e["id"])
        self.assertEqual(final["status"], "timed_out")
        self.assertLess(final["result"]["elapsed_seconds"], 5)

    def test_cancel_job(self):
        e = self.card(delay=6)
        self.e.approve(e["id"], e["sha"])
        wait_for(lambda: self.s.experiment(e["id"])["status"] == "running")
        self.e.cancel(e["id"])
        self.assertEqual(self.complete(e["id"])["status"], "cancelled")

    def test_changed_source_requires_new_card(self):
        e = self.card()
        self.fixture.write_text('print("changed")')
        with self.assertRaises(ValueError):
            self.e.approve(e["id"], e["sha"])

    def test_no_arbitrary_parameter_or_budget_expansion(self):
        with self.assertRaises(ValueError):
            self.e.draft(
                self.r["id"], "cpu-fixture", {"delay": 0, "cmd": "sh"}, "q", "d", "s", 5
            )
        with self.assertRaises(ValueError):
            self.card(seconds=11)

    def test_reject_card(self):
        e = self.card()
        self.e.reject(e["id"])
        with self.assertRaises(ValueError):
            self.e.approve(e["id"], e["sha"])


class HTTPTests(Base):
    def setUp(self):
        super().setUp()
        self.http = make_server(self.c, 0)
        self.thread = threading.Thread(target=self.http.serve_forever, daemon=True)
        self.thread.start()
        self.url = "http://127.0.0.1:" + str(self.http.server_address[1])

    def tearDown(self):
        self.http.shutdown()
        self.http.app.close()
        self.http.server_close()
        super().tearDown()

    def request(self, path, body=None, auth=True, headers=None):
        h = {"Authorization": "Bearer " + self.c.token} if auth else {}
        if body is not None:
            h["Content-Type"] = "application/json"
        h.update(headers or {})
        req = urllib.request.Request(
            self.url + path,
            data=json.dumps(body).encode() if body is not None else None,
            headers=h,
        )
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, r.read(), r.headers
        except urllib.error.HTTPError as r:
            with r:
                return r.code, r.read(), r.headers

    def test_auth_host_origin_and_no_path_traversal(self):
        self.assertEqual(self.request("/api/tasks", auth=False)[0], 403)
        self.assertEqual(
            self.request("/api/tasks", headers={"Origin": "https://evil.example"})[0],
            403,
        )
        self.assertEqual(
            self.request("/api/tasks", headers={"Host": "evil.example"})[0], 403
        )
        self.assertEqual(self.request("/../../config.json")[0], 404)

    def test_real_end_to_end_cpu_run_and_download(self):
        status, body, _ = self.request(
            "/api/runs",
            {"task_id": 6, "mode": "diagnose", "provider": "cpu", "goal": "检查成功率"},
        )
        self.assertEqual(status, 201)
        ident = json.loads(body)["id"]
        wait_for(lambda: self.http.app.store.run(ident)["status"] == "completed")
        status, body, _ = self.request("/api/runs/" + ident + "/report")
        self.assertEqual(status, 200)
        d = json.loads(body)
        self.assertEqual(
            d["run"]["report"]["analyses"][0]["totals"]["P"]["successes"], 114
        )
        self.assertGreater(len(d["events"]), 6)

    def test_fixed_recompute_has_no_goal_model_or_job(self):
        with patch(
            "microduck_lab.coach.AppServer", side_effect=AssertionError("model called")
        ):
            status, body, _ = self.request("/api/cases/handoff96/recompute", {})
            self.assertEqual(status, 201)
            ident = json.loads(body)["id"]
            wait_for(lambda: self.http.app.store.run(ident)["status"] == "completed")
            _, body, _ = self.request("/api/runs/" + ident + "/report")
            report = json.loads(body)["run"]["report"]
            self.assertFalse(report["input_contract"]["natural_language_input"])
            self.assertEqual(report["analyses"][0], catalog.analyze("handoff96"))
            self.assertFalse((self.c.data_dir / "jobs").exists())
        self.assertEqual(
            self.request("/api/cases/handoff96/recompute", {"goal": "train"})[0], 400
        )
        self.assertEqual(
            self.request("/api/cases/handoff96/recompute", {}, auth=False)[0], 403
        )

    def test_historical_basketball_record_does_not_create_run(self):
        _, before, _ = self.request("/api/runs")
        status, body, _ = self.request("/api/cases/basketball-acceptance")
        self.assertEqual(status, 200)
        record = json.loads(body)
        self.assertTrue(record["not_a_live_run"])
        self.assertEqual(record["summary"]["actual_ppo_updates"], 5)
        self.assertTrue(record["summary"]["original_checkpoint_unchanged"])
        _, after, _ = self.request("/api/runs")
        self.assertEqual(before, after)

    def test_unknown_fields_and_unexpected_approval(self):
        status, _, _ = self.request(
            "/api/runs",
            {
                "task_id": 6,
                "mode": "coach",
                "provider": "cpu",
                "goal": "test",
                "auto_approve": True,
            },
        )
        self.assertEqual(status, 400)
        status, _, _ = self.request(
            "/api/experiments/" + "0" * 32 + "/approve",
            {"sha": "0" * 64, "confirm": True},
        )
        self.assertEqual(status, 400)

    def test_port_collision_does_not_interrupt_existing_runs(self):
        r = self.http.app.store.create_run(6, "inspect", "cpu", "pending")
        with self.assertRaises(OSError):
            make_server(self.c, self.http.server_address[1])
        self.assertEqual(self.http.app.store.run(r["id"])["status"], "queued")

    def test_second_server_cannot_share_runtime_directory(self):
        r = self.http.app.store.create_run(6, "inspect", "cpu", "pending")
        with self.assertRaises(RuntimeError):
            make_server(self.c, 0)
        self.assertEqual(self.http.app.store.run(r["id"])["status"], "queued")

    def test_task_profiles_require_auth_and_cover_eight_tasks(self):
        self.assertEqual(self.request("/api/tasks/3/profile", auth=False)[0], 403)
        for task in range(1, 9):
            status, body, _ = self.request(f"/api/tasks/{task}/profile")
            self.assertEqual(status, 200)
            profile = json.loads(body)
            self.assertTrue(profile["python"].startswith("/srv/"))
            if task != 1:
                self.assertEqual(profile["task_id"], task)
        self.assertEqual(self.request("/api/tasks/9/profile")[0], 404)

    def test_static_csp_and_script_load(self):
        status, body, headers = self.request("/", auth=False)
        self.assertEqual(status, 200)
        self.assertIn("frame-ancestors", headers["Content-Security-Policy"])
        self.assertIn(b"/app.js", body)
        self.assertEqual(self.request("/app.js", auth=False)[0], 200)


if __name__ == "__main__":
    unittest.main()
