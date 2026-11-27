"""Explicit human approval separates planning from fixed, administrator-owned commands."""

from __future__ import annotations
import hashlib, json, re, shlex, subprocess, sys, threading
from pathlib import Path
from .catalog import digest
from .contracts import validate


def fingerprint(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


class Executor:
    def __init__(self, config, store):
        self.config = config
        self.store = store
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.on_complete = None
        self._progress = {}
        self._adapters = {}
        for a in config.adapters:
            self._validate_adapter(a)
            if a["id"] in self._adapters:
                raise ValueError("Duplicate adapter id")
            self._adapters[a["id"]] = a
        self.monitor = threading.Thread(target=self._monitor, daemon=True)
        self.monitor.start()

    @staticmethod
    def _validate_adapter(a):
        required = {
            "id",
            "task_id",
            "title",
            "transport",
            "argv",
            "cwd",
            "parameters",
            "max_seconds",
            "gpus",
        }
        if not required <= set(a):
            raise ValueError("Adapter missing required fields")
        if (
            set(a)
            - required
            - {
                "host",
                "remote_root",
                "python",
                "env",
                "source_files",
                "result_contract",
                "review_after_completion",
                "collect_artifacts",
            }
        ):
            raise ValueError("Unknown adapter fields")
        if not re.fullmatch(r"[a-z0-9_-]{1,80}", a["id"]):
            raise ValueError("Invalid adapter id")
        if a["task_id"] not in range(1, 9) or a["transport"] not in ("local", "ssh"):
            raise ValueError("Invalid adapter task/transport")
        if (
            not isinstance(a["argv"], list)
            or not a["argv"]
            or any(not isinstance(v, str) or "\x00" in v for v in a["argv"])
        ):
            raise ValueError("Invalid argv")
        if not str(a["cwd"]).startswith("/") or not a["argv"][0].startswith("/"):
            raise ValueError("Adapter cwd and executable must be absolute")
        if (
            type(a["gpus"]) is not int
            or not 0 <= a["gpus"] <= 8
            or type(a["max_seconds"]) is not int
            or not 1 <= a["max_seconds"] <= 86400
        ):
            raise ValueError("Invalid resource caps")
        if (
            a["parameters"].get("type") != "object"
            or a["parameters"].get("additionalProperties") is not False
        ):
            raise ValueError("Strict parameter object schema required")
        for k, s in a["parameters"].get("properties", {}).items():
            if s.get("type") not in ("integer", "number", "string", "boolean"):
                raise ValueError("Only scalar adapter parameters supported")
            if s["type"] == "string" and not s.get("enum"):
                raise ValueError(
                    "String adapter parameters require enum (no arbitrary paths/commands)"
                )
            if s["type"] in ("integer", "number") and not {"minimum", "maximum"} <= set(
                s
            ):
                raise ValueError("Numeric parameters require bounds")
        for v in a["argv"]:
            if "{" in v or "}" in v:
                if (
                    not re.fullmatch(r"\{[a-zA-Z0-9_]+\}", v)
                    or v[1:-1] not in a["parameters"]["properties"]
                ):
                    raise ValueError("Placeholders must occupy one argv item")
        if a["transport"] == "ssh":
            if not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9_.@-]{0,200}", a.get("host", "")
            ):
                raise ValueError("Use a trusted SSH-config alias or user@host")
            if not a.get("remote_root", "").startswith("/") or not a.get(
                "python", ""
            ).startswith("/"):
                raise ValueError("SSH remote_root/python must be absolute")
        for flag in ("review_after_completion", "collect_artifacts"):
            if flag in a and type(a[flag]) is not bool:
                raise ValueError("Adapter " + flag + " must be boolean")
        for k, v in a.get("env", {}).items():
            if k not in (
                "CUDA_VISIBLE_DEVICES",
                "OMP_NUM_THREADS",
                "MUJOCO_GL",
                "PYTHONPATH",
            ) or not isinstance(v, str):
                raise ValueError("Unsupported adapter environment")

    def reload_adapters(self, adapters):
        with self.lock:
            if self.store.active_experiments():
                raise ValueError(
                    "Cannot reload adapters while a job is active or uncertain"
                )
            new = {}
            for adapter in adapters:
                self._validate_adapter(adapter)
                if adapter["id"] in new:
                    raise ValueError("Duplicate adapter")
                new[adapter["id"]] = adapter
            self._adapters = new
            self.config.adapters = adapters

    def adapters(self, task_id):
        return [
            {
                k: a.get(k)
                for k in (
                    "id",
                    "task_id",
                    "title",
                    "transport",
                    "parameters",
                    "max_seconds",
                    "gpus",
                    "result_contract",
                )
            }
            for a in self._adapters.values()
            if a["task_id"] == task_id
        ]

    def _sources(self, a):
        # Source files are local review copies; SSH source identity must also be emitted by the adapter result.
        result = {}
        for p in a.get("source_files", []):
            path = Path(p)
            if not path.is_absolute() or not path.is_file():
                raise ValueError("Adapter source file is missing")
            result[p] = digest(path)
        return result

    def draft(
        self, run_id, adapter_id, parameters, question, decision, stop_rule, seconds
    ):
        a = self._adapters.get(adapter_id)
        run = self.store.run(run_id)
        if not a or not run or a["task_id"] != run["task"]:
            raise ValueError(
                "No matching registered adapter; administrator configuration required"
            )
        validate(parameters, a["parameters"])
        if type(seconds) is not int or not 1 <= seconds <= a["max_seconds"]:
            raise ValueError("Requested deadline exceeds adapter cap")
        argv = [
            str(parameters[v[1:-1]]).lower()
            if isinstance(parameters.get(v[1:-1]), bool)
            else str(parameters[v[1:-1]])
            if v.startswith("{")
            else v
            for v in a["argv"]
        ]
        card = {
            "adapter_id": adapter_id,
            "adapter_sha256": fingerprint(a),
            "task_id": run["task"],
            "title": a["title"],
            "question": question,
            "decision_after_result": decision,
            "stop_rule": stop_rule,
            "parameters": parameters,
            "transport": a["transport"],
            "argv": argv,
            "cwd": a["cwd"],
            "timeout_seconds": seconds,
            "gpus": a["gpus"],
            "gpu_hours_cap": a["gpus"] * (seconds + 3) / 3600,
            "source_hashes": self._sources(a),
            "result_contract": a.get(
                "result_contract",
                "result.json supplied by trusted adapter; process success alone is not task success",
            ),
            "retry_policy": "never automatically retry; uncertain SSH launch requires inspection",
            "approval_required": True,
            "review_after_completion": bool(a.get("review_after_completion")),
            "collect_artifacts": bool(a.get("collect_artifacts")),
        }
        return self.store.create_experiment(run_id, card, fingerprint(card))

    def approve(self, ident, sha):
        with self.lock:
            exp = self.store.experiment(ident)
            if not exp:
                raise ValueError("Unknown experiment")
            if sha != exp["sha"] or fingerprint(exp["card"]) != sha:
                raise ValueError("Card fingerprint mismatch")
            card = exp["card"]
            a = self._adapters.get(card["adapter_id"])
            if (
                not a
                or fingerprint(a) != card["adapter_sha256"]
                or self._sources(a) != card["source_hashes"]
            ):
                raise ValueError("Adapter changed; create and review a new card")
            if self.store.active_experiments():
                raise ValueError("Another execution is active or unresolved")
            if not self.store.transition_experiment(ident, "draft", "launching"):
                raise ValueError("Card already resolved; duplicate launch rejected")
            self.store.transition_run(
                exp["run_id"], ["awaiting_approval", "completed"], "executing"
            )
            self.store.event(
                exp["run_id"],
                "experiment_approved",
                {"id": ident, "sha": sha, "actor": "local_user"},
            )
            threading.Thread(
                target=self._launch, args=(ident, a, card), daemon=True
            ).start()
        return self.store.experiment(ident)

    def reject(self, ident):
        if not self.store.transition_experiment(ident, "draft", "rejected"):
            raise ValueError("Only draft cards may be rejected")
        return self.store.experiment(ident)

    def _root(self, a, ident):
        return (
            (Path(a["remote_root"]) / ident)
            if a["transport"] == "ssh"
            else self.config.data_dir / "jobs" / ident
        )

    def _ssh(self, a, code, payload, timeout=20):
        command = shlex.join([a["python"], "-c", code])
        r = subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=8",
                a["host"],
                command,
            ],
            input=json.dumps(payload),
            text=True,
            capture_output=True,
            timeout=timeout,
        )
        if r.returncode:
            raise RuntimeError("SSH transport failed (no automatic retry of launch)")
        return json.loads(r.stdout)

    def _launch(self, ident, a, card):
        root = self._root(a, ident)
        req = {
            "argv": card["argv"],
            "cwd": a["cwd"],
            "env": a.get("env", {}),
            "timeout_seconds": card["timeout_seconds"],
        }
        try:
            if a["transport"] == "local":
                root.mkdir(parents=True, exist_ok=False, mode=0o700)
                (root / "request.json").write_text(json.dumps(req))
                worker = Path(__file__).with_name("job_worker.py")
                with (root / "supervisor.log").open("wb") as log:
                    proc = subprocess.Popen(
                        [sys.executable, str(worker), str(root)],
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=log,
                        start_new_session=True,
                    )
                    threading.Thread(target=proc.wait, daemon=True).start()
            else:
                code = "import json,sys,os,subprocess; from pathlib import Path; d=json.load(sys.stdin); p=Path(d['root']); p.mkdir(parents=True,exist_ok=False,mode=448); (p/'worker.py').write_text(d['worker']); (p/'request.json').write_text(json.dumps(d['request'])); f=(p/'supervisor.log').open('wb'); subprocess.Popen([sys.executable,str(p/'worker.py'),str(p)],stdin=subprocess.DEVNULL,stdout=f,stderr=f,start_new_session=True); print(json.dumps({'launched':True}))"
                self._ssh(
                    a,
                    code,
                    {
                        "root": str(root),
                        "worker": Path(__file__).with_name("job_worker.py").read_text(),
                        "request": req,
                    },
                )
            self.store.transition_experiment(ident, "launching", "running")
        except Exception as exc:
            status = "unknown" if a["transport"] == "ssh" else "failed"
            self.store.transition_experiment(
                ident, "launching", status, error=str(exc)[:500]
            )

    def _read_status(self, a, ident):
        root = self._root(a, ident)
        if a["transport"] == "local":
            p = root / "status.json"
            return json.loads(p.read_text()) if p.exists() else None
        code = "import json,sys; from pathlib import Path; root=Path(json.load(sys.stdin)['root']); p=root/'status.json'; d=json.loads(p.read_text()) if p.exists() else None; progress=root/'progress.json'; d.update(progress=json.loads(progress.read_text())) if d and progress.exists() else None; print(json.dumps(d))"
        return self._ssh(a, code, {"root": str(root)})

    def cancel(self, ident):
        e = self.store.experiment(ident)
        if not e or e["status"] not in ("running", "unknown"):
            raise ValueError("Job is not cancellable yet")
        a = self._adapters[e["card"]["adapter_id"]]
        root = self._root(a, ident)
        if a["transport"] == "local":
            (root / "cancel").touch()
        else:
            self._ssh(
                a,
                "import json,sys; from pathlib import Path; (Path(json.load(sys.stdin)['root'])/'cancel').touch(); print('{}')",
                {"root": str(root)},
            )
        self.store.event(e["run_id"], "job_cancel_requested", {"id": ident})

    def collect_artifacts(self, adapter, ident, manifest):
        from pathlib import PurePosixPath

        if not isinstance(manifest, list) or len(manifest) > 40:
            raise ValueError("Invalid artifact manifest")
        if sum(x.get("bytes", 0) for x in manifest) > 64 * 1024 * 1024:
            raise ValueError("Artifacts exceed64MiB")
        destination = self.config.data_dir / "artifacts" / ident
        destination.mkdir(parents=True, exist_ok=True)
        rows = []
        for item in manifest:
            name = item["name"]
            rel = PurePosixPath(name)
            if (
                rel.is_absolute()
                or ".." in rel.parts
                or not rel.parts
                or not re.fullmatch(r"[a-f0-9]{64}", item["sha256"])
            ):
                raise ValueError("Unsafe artifact name/hash")
            if (
                type(item["bytes"]) is not int
                or not 0 <= item["bytes"] <= 512 * 1024 * 1024
            ):
                raise ValueError("Artifact too large")
            local = (destination / name).resolve()
            if not local.is_relative_to(destination.resolve()):
                raise ValueError("Artifact escapes local destination")
            local.parent.mkdir(parents=True, exist_ok=True)
            code = "import json,sys; from pathlib import Path; d=json.load(sys.stdin); root=Path(d['root']).resolve(); p=(root/d['name']).resolve(); assert p.is_relative_to(root) and p.is_file() and p.stat().st_size==d['bytes']; sys.stdout.buffer.write(p.read_bytes())"
            if adapter["transport"] == "ssh":
                command = shlex.join([adapter["python"], "-c", code])
                tmp = local.with_suffix(local.suffix + ".download")
                with tmp.open("wb") as out:
                    result = subprocess.run(
                        [
                            "ssh",
                            "-o",
                            "BatchMode=yes",
                            "-o",
                            "ConnectTimeout=8",
                            adapter["host"],
                            command,
                        ],
                        input=json.dumps(
                            {
                                "root": str(self._root(adapter, ident)),
                                "name": name,
                                "bytes": item["bytes"],
                            }
                        ).encode(),
                        stdout=out,
                        stderr=subprocess.PIPE,
                        timeout=90,
                    )
                if result.returncode:
                    raise RuntimeError("Artifact transfer failed: " + name)
                if tmp.stat().st_size != item["bytes"] or digest(tmp) != item["sha256"]:
                    tmp.unlink()
                    raise ValueError("Artifact checksum mismatch")
                tmp.replace(local)
            else:
                import shutil

                source = (self._root(adapter, ident) / name).resolve()
                if not source.is_relative_to(self._root(adapter, ident).resolve()):
                    raise ValueError("Artifact escapes job root")
                if digest(source) != item["sha256"]:
                    raise ValueError("Artifact checksum mismatch")
                shutil.copyfile(source, local)
            rows.append(dict(item))
        (destination / "manifest.json").write_text(json.dumps(rows, indent=2))
        return rows

    def recover_artifacts(self, ident):
        exp = self.store.experiment(ident)
        previous = (exp or {}).get("result") or {}
        if (
            not exp
            or exp["status"] != "failed"
            or not previous.get("artifact_error")
            or previous.get("exit_code") != 0
            or previous.get("output", {}).get("status") != "PASS"
        ):
            raise ValueError(
                "Only delivery failures from a successful GPU process can be recovered without retraining"
            )
        if not self.store.transition_experiment(
            ident, "failed", "recovering", result=previous
        ):
            raise ValueError("Recovery already started")
        self.store.event(
            exp["run_id"],
            "artifact_recovery_started",
            {"id": ident, "gpu_restarted": False},
        )
        threading.Thread(
            target=self._recover_artifacts, args=(exp, previous), daemon=True
        ).start()
        return {"requested": True, "status": "recovering", "gpu_restarted": False}

    def _recover_artifacts(self, exp, previous):
        ident = exp["id"]
        adapter = self._adapters[exp["card"]["adapter_id"]]
        try:
            current = self._read_status(adapter, ident)
            if (
                current.get("status") != "completed"
                or current.get("exit_code") != 0
                or fingerprint(current.get("output"))
                != fingerprint(previous.get("output"))
            ):
                raise ValueError(
                    "Remote completed output changed; no recovery accepted"
                )
            manifest = current["output"].get("artifacts", [])
            # v0.2 first acceptance accidentally included a mutable progress file.
            # Keep original output/manifest unchanged; explicitly record exclusion.
            immutable = [x for x in manifest if x["name"] != "progress.json"]
            current["local_artifacts"] = self.collect_artifacts(
                adapter, ident, immutable
            )
            current["artifact_recovery"] = {
                "gpu_restarted": False,
                "original_error": previous["artifact_error"],
                "original_manifest_sha256": fingerprint(manifest),
                "excluded_volatile_files": [
                    x["name"] for x in manifest if x["name"] == "progress.json"
                ],
                "immutable_artifacts_verified": len(immutable),
            }
            if self.store.transition_experiment(
                ident, "recovering", "completed", result=current
            ):
                self.store.event(
                    exp["run_id"],
                    "artifact_recovery_completed",
                    {"id": ident, **current["artifact_recovery"]},
                )
                self.store.transition_run(exp["run_id"], "failed", "completed")
                if exp["card"].get("review_after_completion") and self.on_complete:
                    self.on_complete(ident)
        except Exception as exc:
            previous["recovery_error"] = str(exc)
            self.store.transition_experiment(
                ident, "recovering", "failed", result=previous, error=str(exc)
            )
            self.store.event(
                exp["run_id"],
                "artifact_recovery_failed",
                {"id": ident, "error": str(exc), "gpu_restarted": False},
            )

    def _monitor(self):
        while not self.stop.wait(0.5):
            for e in self.store.active_experiments():
                if e["status"] not in ("launching", "running", "unknown"):
                    continue
                a = self._adapters.get(e["card"]["adapter_id"])
                if not a or fingerprint(a) != e["card"]["adapter_sha256"]:
                    continue
                try:
                    status = self._read_status(a, e["id"])
                    if not status:
                        continue
                    progress = status.get("progress")
                    if progress and self._progress.get(e["id"]) != progress.get(
                        "phase"
                    ):
                        self._progress[e["id"]] = progress.get("phase")
                        self.store.event(
                            e["run_id"], "job_progress", {"id": e["id"], **progress}
                        )
                    final = status.get("status")
                    if final not in (
                        "running",
                        "completed",
                        "failed",
                        "cancelled",
                        "timed_out",
                    ):
                        continue
                    if final == "running":
                        if e["status"] == "unknown":
                            self.store.transition_experiment(
                                e["id"], "unknown", "running"
                            )
                        continue
                    if final == "completed" and e["card"].get("collect_artifacts"):
                        try:
                            status["local_artifacts"] = self.collect_artifacts(
                                a,
                                e["id"],
                                status.get("output", {}).get("artifacts", []),
                            )
                        except Exception as exc:
                            final = "failed"
                            status["status"] = "failed"
                            status["artifact_error"] = str(exc)
                    if self.store.transition_experiment(
                        e["id"],
                        ["launching", "running", "unknown"],
                        final,
                        result=status,
                    ):
                        self.store.event(
                            e["run_id"],
                            "job_finished",
                            {
                                "id": e["id"],
                                "result": status,
                                "note": "Exit code is execution status, not robot task success; review adapter metrics.",
                            },
                        )
                        self.store.transition_run(
                            e["run_id"],
                            "executing",
                            "completed" if final == "completed" else "failed",
                            error=status.get("error") if final != "completed" else None,
                        )
                        if (
                            final == "completed"
                            and e["card"].get("review_after_completion")
                            and self.on_complete
                        ):
                            try:
                                self.on_complete(e["id"])
                            except Exception as exc:
                                self.store.event(
                                    e["run_id"],
                                    "auto_review_failed",
                                    {"id": e["id"], "error": str(exc)},
                                )
                except Exception:
                    continue  # disconnected SSH: supervisor still owns the deadline; retain unresolved state

    def close(self):
        self.stop.set()
        self.monitor.join(timeout=25)
