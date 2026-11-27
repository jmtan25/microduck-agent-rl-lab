"""Bounded multi-task worker: verify assets, execute recipes, return new artifacts."""

from pathlib import Path
import argparse, hashlib, importlib.util, json, os, socket, subprocess, time

try:
    from .task_recipes import (
        inputs,
        parameters,
        validate_profile,
        validate_parameters,
        evaluation_command,
    )
except ImportError:
    from task_recipes import (
        inputs,
        parameters,
        validate_profile,
        validate_parameters,
        evaluation_command,
    )


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, data):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def probe(profile, check_packages=True):
    p = validate_profile(profile)
    files, trees = inputs(p)
    errors = []
    hashes = {}
    for key, value in files.items():
        path = Path(value)
        if not path.is_file():
            errors.append("Missing " + key + ": " + str(path))
        else:
            hashes[str(path)] = sha(path)
    excluded = {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".cache",
        "runs",
        "logs",
        "outputs",
        "recording",
    }
    for key, value in trees.items():
        root = Path(value)
        if not root.is_dir():
            errors.append("Missing " + key + ": " + str(root))
            continue
        count = 0
        for path in sorted(root.rglob("*")):
            if any(
                part in excluded for part in path.relative_to(root).parts
            ) or path.suffix in (".pyc", ".pyo", ".log", ".mp4"):
                continue
            if path.is_file():
                hashes[str(path)] = sha(path)
                count += 1
        if not count:
            errors.append("Empty input tree: " + key)
    required = ["numpy", "mujoco"]
    if p["task_id"] in (2, 3, 4, 6, 7):
        required += ["torch", "mjlab", "onnx", "onnxruntime"]
    elif p["task_id"] == 5:
        required += ["torch", "motrix_rl", "onnxruntime"]
    elif p["task_id"] == 8:
        required += ["onnxruntime", "websocket", "imageio"]
    packages = (
        {name: importlib.util.find_spec(name) is not None for name in required}
        if check_packages
        else {}
    )
    errors += [
        "Missing Python module: " + name
        for name, exists in packages.items()
        if not exists
    ]
    return {
        "ready": not errors,
        "errors": errors,
        "input_hashes": hashes,
        "packages": packages,
        "gpu_compute_started": False,
    }


def plan(profile, operation, values, root, runtime):
    p = validate_profile(profile)
    task = p["task_id"]
    validate_parameters(task, operation, values)
    if operation not in p["operations"]:
        raise ValueError("Operation not enabled in profile")
    root = Path(root)
    runtime = Path(runtime)
    stages = []
    if operation == "navigate":
        stages.append(
            {
                "name": "navigation",
                "engine": "managed_lightnav",
                "output": str(root / "navigation"),
                "scene": values["scene"],
            }
        )
    else:
        stages.append(
            {
                "name": "baseline" if operation == "train" else operation,
                "argv": evaluation_command(
                    p,
                    values,
                    root / ("baseline" if operation == "train" else operation),
                ),
            }
        )
        if operation == "train":
            stages += [
                {
                    "name": "training",
                    "engine": {3: "PPO", 4: "PPO", 5: "FastSAC", 6: "get-up PPO"}[task],
                    "parameters": values,
                    "output": str(root / "training"),
                },
                {
                    "name": "candidate",
                    "argv": evaluation_command(
                        p,
                        values,
                        root / "candidate",
                        str(root / "training/candidate.onnx"),
                    ),
                },
            ]
    return {
        "task_id": task,
        "operation": operation,
        "gpu_count": 0 if task == 7 else 1,
        "stages": stages,
        "new_training": operation == "train",
        "preview_only": True,
    }


def switch_board(p):
    model = Path(p["hbm"])
    request = {
        "op": "upload_and_switch",
        "task": "walking",
        "size": model.stat().st_size,
        "sha256": sha(model),
    }
    transform = model.with_suffix(".input_transform.json")
    if transform.exists():
        request["input_transform"] = json.loads(transform.read_text())
    with socket.create_connection(
        (p["board_host"], p["board_control_port"]), timeout=10
    ) as sock:
        sock.settimeout(60)
        sock.sendall((json.dumps(request) + "\n").encode())
        with model.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                sock.sendall(block)
        response = json.loads(sock.makefile("rb").readline(1024 * 1024))
    if not response.get("ok") or response.get("sha256") != request["sha256"]:
        raise RuntimeError("Board rejected upload or returned a different model hash")
    return {"model_sha256": request["sha256"], "board_confirmed": True}


def execute(binding, operation, values, root):
    p = binding["profile"]
    task = p["task_id"]
    root = Path(root)
    runtime = Path(__file__).resolve().parent
    recipe = plan(p, operation, values, root, runtime)
    # CPU-only verification occurs before GPU selection or board mutation.
    actual = probe(p)
    if not actual["ready"]:
        raise RuntimeError("; ".join(actual["errors"]))
    if actual["input_hashes"] != binding["input_hashes"]:
        raise RuntimeError(
            "Input files changed since connect; reconnect and review a new card"
        )
    for name, digest in binding["runtime_hashes"].items():
        if sha(runtime / name) != digest:
            raise RuntimeError("Runtime changed: " + name)
    if (root / "recipe.json").exists():
        raise RuntimeError("Job already started; no implicit retry")
    save(root / "recipe.json", recipe)
    env = os.environ.copy()
    env.update(
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        MUJOCO_GL="egl",
        WANDB_MODE="disabled",
        MICRODUCK_VALIDATION_RUN_ID=root.name,
    )
    if task == 3:
        env["MICRODUCK_STILT_HEIGHT_CM"] = str(values["stilt_height_cm"])
        env["MICRODUCK_STILT_BLEND"] = "0.5"
    root_python = p.get("source_repo", p.get("playground_root", ""))
    if root_python:
        env["PYTHONPATH"] = (
            str(Path(root_python) / "src") + os.pathsep + env.get("PYTHONPATH", "")
        )
    lock = None
    started = time.time()
    records = {}
    try:
        if recipe["gpu_count"]:
            from basketball_pipeline import choose_gpu

            uuid, lock = choose_gpu(binding["gpu"], binding["lock_root"])
            env["CUDA_VISIBLE_DEVICES"] = uuid
        else:
            env["CUDA_VISIBLE_DEVICES"] = ""
        # Training and navigation imports inherit the same bounded worker environment.
        os.environ.update(env)
        if task == 7:
            save(root / "board.json", switch_board(p))
        for stage in recipe["stages"]:
            name = stage["name"]
            out = root / name
            out.mkdir(exist_ok=False)
            save(
                root / "progress.json",
                {
                    "phase": name,
                    "completed_phases": list(records),
                    "elapsed_seconds": time.time() - started,
                },
            )
            if name == "training":
                from task_training import train

                record = train(p, values, out)
                for filename in ("checkpoint.pt", "candidate.onnx"):
                    if not (out / filename).is_file():
                        raise RuntimeError("Training did not produce " + filename)
                record.update(
                    checkpoint_sha256=sha(out / "checkpoint.pt"),
                    onnx_sha256=sha(out / "candidate.onnx"),
                )
            elif name == "navigation":
                from navigation_worker import run

                record = run(p, values, out)
            else:
                cwd = (
                    p["motrix_root"]
                    if task == 5
                    else p.get("source_repo", p["playground_root"])
                )
                save(out / "command.json", {"argv": stage["argv"], "cwd": cwd})
                with (out / "worker.log").open("wb") as log:
                    subprocess.run(
                        stage["argv"],
                        cwd=cwd,
                        env=env,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        check=True,
                    )
                report = out / "video.json"
                video = out / "video.mp4"
                if (
                    not report.is_file()
                    or not video.is_file()
                    or not video.stat().st_size
                ):
                    raise RuntimeError("Task returned without its report/video")
                record = json.loads(report.read_text())
                if record.get("steps", 0) <= 0:
                    raise RuntimeError("Report contains no control steps")
                expected = (
                    str(root / "training/candidate.onnx")
                    if name == "candidate"
                    else p.get("onnx")
                )
                if task in (2, 3, 4, 5) and record.get("onnx_sha256") != sha(expected):
                    raise RuntimeError("Evaluation used a different policy")
                if task == 6:
                    getup = (
                        str(root / "training/candidate.onnx")
                        if name == "candidate"
                        else p["getup_onnx"]
                    )
                    if record.get("climber_onnx_sha256") != sha(
                        p["climber_onnx"]
                    ) or record.get("getup_onnx_sha256") != sha(getup):
                        raise RuntimeError(
                            "Ladder evaluation policy pair differs from card"
                        )
                if record.get("run_id") != root.name:
                    raise RuntimeError("Report run identifier does not match this job")
            save(out / "result.json", record)
            records[name] = record
        artifacts = []
        for path in sorted(root.rglob("*")):
            rel = path.relative_to(root)
            if (
                not path.is_file()
                or "recipe" in rel.parts
                or "runs" in rel.parts
                or "scenes" in rel.parts
                or path.name in ("model.ready", "resume.pt")
            ):
                continue
            if len(rel.parts) < 2 or path.suffix not in (
                ".json",
                ".pt",
                ".onnx",
                ".mp4",
                ".log",
            ):
                continue
            if path.stat().st_size > 512 * 1024 * 1024:
                raise RuntimeError("Artifact exceeds transfer cap: " + str(rel))
            artifacts.append(
                {"name": str(rel), "bytes": path.stat().st_size, "sha256": sha(path)}
            )
        save(
            root / "result.json",
            {
                "schema_version": 1,
                "kind": "microduck_task_workflow",
                "status": "PASS",
                "task_id": task,
                "operation": operation,
                "operation_completed": True,
                "new_training": operation == "train",
                "new_robot_evaluation": True,
                "parameters": values,
                "phases": records,
                "artifacts": artifacts,
                "elapsed_seconds": time.time() - started,
            },
        )
        save(
            root / "progress.json",
            {
                "phase": "complete",
                "completed_phases": list(records),
                "elapsed_seconds": time.time() - started,
            },
        )
    finally:
        if lock:
            lock.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--binding", required=True)
    parser.add_argument("--binding-sha", required=True)
    parser.add_argument("--operation", required=True)
    base, _ = parser.parse_known_args()
    if sha(base.binding) != base.binding_sha:
        raise ValueError("Binding hash mismatch")
    binding = json.loads(Path(base.binding).read_text())
    task = binding["profile"]["task_id"]
    for name, schema in parameters(task, base.operation)["properties"].items():
        parser.add_argument(
            "--" + name.replace("_", "-"),
            required=True,
            type={"integer": int, "number": float, "string": str}[schema["type"]],
        )
    args = parser.parse_args()
    values = {
        name: getattr(args, name)
        for name in parameters(task, args.operation)["properties"]
    }
    root = Path(os.environ["MICRODUCK_JOB_DIR"])
    try:
        execute(binding, args.operation, values, root)
    except Exception as exc:
        save(
            root / "task_error.json",
            {"type": type(exc).__name__, "error": str(exc), "automatic_retry": False},
        )
        raise


if __name__ == "__main__":
    main()
