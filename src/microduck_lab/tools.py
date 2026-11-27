"""The entire model-visible capability surface. No shell, approval or free file reads."""

import importlib.util, json, platform, shutil
from . import catalog
from .contracts import obj, string, TASK, validate

SCHEMAS = {
    "inspect_task": obj({"task_id": TASK}),
    "inspect_environment": obj({"task_id": TASK}),
    "read_knowledge": obj({"task_id": TASK}),
    "list_evidence": obj({"task_id": TASK}),
    "analyze_evidence": obj({"case_id": string(80)}),
    "list_experiments": obj({"task_id": TASK}),
    "read_experiment": obj({"experiment_id": string(32)}),
    "list_adapters": obj({"task_id": TASK}),
    "draft_experiment": obj(
        {
            "adapter_id": string(80),
            "parameters_json": string(4000),
            "question": string(),
            "expected_decision": string(),
            "stop_rule": string(),
            "timeout_seconds": {"type": "integer", "minimum": 1, "maximum": 86400},
        }
    ),
}
DESCRIPTIONS = {
    "inspect_task": "Read the selected task contract, prerequisites and capability limits.",
    "inspect_environment": "CPU-only inspection of registered workspace assets and installed Python packages; never runs a notebook or GPU.",
    "read_knowledge": "Read curated task-specific lessons, evidence strength and source attribution.",
    "list_evidence": "List recorded evidence for this task. Archives are not new experiments.",
    "analyze_evidence": "Recompute statistics from the selected recorded evidence, including separate repeats and uncertainty.",
    "list_experiments": "List recent real experiments for this task, including current state and whether results are available.",
    "read_experiment": "Read a completed or pending experiment, exact card, actual output and downloaded artifact metadata. These are live job records, not archived research cases.",
    "list_adapters": "List administrator-registered execution adapters and parameter constraints; missing adapters cannot run.",
    "draft_experiment": "Draft an immutable experiment card using a registered adapter. Does NOT approve or launch any process. parameters_json must encode exactly the adapter parameter schema.",
}


def specs():
    return [
        {
            "type": "function",
            "name": k,
            "description": DESCRIPTIONS[k],
            "inputSchema": v,
            "deferLoading": False,
        }
        for k, v in SCHEMAS.items()
    ]


class ToolService:
    def __init__(self, config, store, executor):
        self.config = config
        self.store = store
        self.executor = executor

    def call(self, name, args, run_id):
        if name not in SCHEMAS:
            raise ValueError("Tool not allowed")
        validate(args, SCHEMAS[name])
        run = self.store.run(run_id)
        if not run:
            raise ValueError("Unknown run")
        if "task_id" in args and args["task_id"] != run["task"]:
            raise ValueError("Tool is scoped to the selected task")
        self.store.event(run_id, "tool_call", {"tool": name, "arguments": args})
        result = self._call(name, args, run)
        self.store.event(run_id, "tool_result", {"tool": name, "result": result})
        return result

    def _call(self, name, a, run):
        if name == "inspect_task":
            task = dict(catalog.task(a["task_id"]))
            if a["task_id"] != 1:
                from .runtimes.task_recipes import TASKS, parameters

                task["workflow_recipes"] = {
                    op: parameters(a["task_id"], op)
                    for op in TASKS[a["task_id"]]["operations"]
                }
            return task
        if name == "read_knowledge":
            return {
                "knowledge": catalog.task(a["task_id"])["knowledge"],
                "sources": catalog.task(a["task_id"])["sources"],
            }
        if name == "list_evidence":
            return [
                {k: c[k] for k in ("id", "title", "kind", "provenance")}
                for c in catalog.cases(a["task_id"])
            ]
        if name == "analyze_evidence":
            if a["case_id"] not in [c["id"] for c in catalog.cases(run["task"])]:
                raise ValueError("Evidence is outside selected task")
            return catalog.analyze(a["case_id"])
        if name == "list_experiments":
            return [
                {
                    "id": e["id"],
                    "status": e["status"],
                    "title": e["card"]["title"],
                    "new_result_available": e["result"] is not None,
                }
                for e in self.store.experiments()
                if e["card"]["task_id"] == run["task"]
            ]
        if name == "read_experiment":
            e = self.store.experiment(a["experiment_id"])
            if not e or e["card"]["task_id"] != run["task"]:
                raise ValueError("Experiment is outside the selected task")
            # Supply verified per-seed results and the original restore audit,
            # not just summary numbers. Never expose arbitrary file access.
            from .catalog import digest

            verified = {}
            allow = {
                "baseline/result.json",
                "training/result.json",
                "candidate/result.json",
                "training/restore_audit.json",
                "baseline/started.json",
                "training/started.json",
                "candidate/started.json",
                "evaluate/result.json",
                "deploy/result.json",
                "navigation/result.json",
            }
            artifact_root = (self.config.data_dir / "artifacts" / e["id"]).resolve()
            for item in (e.get("result") or {}).get("local_artifacts", []):
                if item["name"] not in allow:
                    continue
                path = (artifact_root / item["name"]).resolve()
                if (
                    not path.is_relative_to(artifact_root)
                    or not path.is_file()
                    or path.stat().st_size > 262144
                    or digest(path) != item["sha256"]
                ):
                    raise ValueError("Verified JSON evidence is unavailable or changed")
                verified[item["name"]] = json.loads(path.read_text())
            review = self.store.review(e["id"])
            if review and review.get("run_id"):
                linked = self.store.run(review["run_id"])
                review = {
                    **review,
                    "run_status": linked["status"],
                    "current_run_is_review": review["run_id"] == run["id"],
                    "read_result_tool_called": any(
                        x["kind"] == "tool_result"
                        and x["data"].get("tool") == "read_experiment"
                        for x in self.store.events(review["run_id"])
                    ),
                }
            return {
                **e,
                "verified_json_evidence": verified,
                "automatic_review_receipt": review,
            }
        if name == "list_adapters":
            return self.executor.adapters(a["task_id"])
        if name == "draft_experiment":
            return self.executor.draft(
                run["id"],
                a["adapter_id"],
                json.loads(a["parameters_json"]),
                a["question"],
                a["expected_decision"],
                a["stop_rule"],
                a["timeout_seconds"],
            )
        if name == "inspect_environment":
            assets = []
            registered = catalog.task(a["task_id"])["workspace_assets"] + [
                x for x in self.config.assets if x["task_id"] == a["task_id"]
            ]
            for item in registered:
                p = self.config.workspace_file(item["relative_path"])
                record = {
                    "id": item["id"],
                    "kind": item["kind"],
                    "status": "not_configured" if p is None else "missing",
                }
                if p and p.is_file():
                    record.update(
                        status="present",
                        bytes=p.stat().st_size,
                        sha256=catalog.digest(p),
                    )
                assets.append(record)
            return {
                "python": platform.python_version(),
                "workspace_configured": bool(self.config.workspace_root),
                "packages": {
                    m: bool(importlib.util.find_spec(m))
                    for m in ("torch", "mujoco", "onnx", "onnxruntime")
                },
                "codex_available": bool(shutil.which(self.config.codex_binary)),
                "assets": assets,
                "remote_backends": [
                    x
                    for x in self.config.connections
                    if x.get("task_id") == a["task_id"]
                ],
                "scope": "CPU metadata only; package presence and saved output do not validate live simulation, GPU or hardware.",
            }
        raise ValueError("Tool not implemented")
