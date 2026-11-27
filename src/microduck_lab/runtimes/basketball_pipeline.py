"""Approved basketball checkpoint -> PPO continuation -> frozen evaluation pipeline.

Executed inside job_worker process group. Never submit detached children or retries.
"""

import argparse, fcntl, hashlib, json, os, subprocess, sys, time
from pathlib import Path


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def save(p, d):
    p = Path(p)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(d, ensure_ascii=False, allow_nan=False, indent=2))
    tmp.replace(p)


def source_hashes(root):
    root = Path(root)
    rows = {}
    for p in sorted((root / "src").rglob("*")):
        if (
            p.is_file()
            and "__pycache__" not in p.parts
            and p.suffix not in (".pyc", ".pyo")
        ):
            rows[str(p.relative_to(root))] = sha(p)
    return rows


def choose_gpu(selection, lock_root):
    rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-gpu=index,uuid,memory.total",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    )
    processes = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid",
            "--format=csv,noheader,nounits",
        ],
        text=True,
        timeout=10,
    )
    busy = {x.split(",")[0].strip() for x in processes.splitlines() if x.strip()}
    for line in rows.splitlines():
        index, uuid, memory = [x.strip() for x in line.split(",")]
        if (
            selection not in ("auto", index, uuid)
            or uuid in busy
            or int(memory) < 12000
        ):
            continue
        Path(lock_root).mkdir(parents=True, exist_ok=True)
        lock = (Path(lock_root) / ("gpu-" + uuid + ".lock")).open("a+")
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            lock.close()
            continue
        return uuid, lock
    raise RuntimeError(
        "No idle compatible GPU is available; no training was started, no automatic retry"
    )


def run(binding_path, binding_sha, iterations, rate, root, action_rate_weight=None):
    root = Path(root)
    if action_rate_weight is not None and (
        not isinstance(action_rate_weight, (float, int))
        or not -2 <= action_rate_weight <= 0
    ):
        raise ValueError("Action-rate reward weight must be between -2 and 0")
    started = time.time()
    assert sha(binding_path) == binding_sha, "Remote binding changed after review"
    b = json.loads(Path(binding_path).read_text())
    runtime = Path(__file__).parent
    assert iterations in (5, 10, 20, 50) and rate in (1e-5, 2e-5, 3e-5), (
        "Unsupported PPO parameters"
    )
    assert sha(b["checkpoint"]) == b["checkpoint_sha256"], "Source checkpoint changed"
    assert source_hashes(b["source_repo"]) == b["source_hashes"], (
        "Upstream code/assets changed"
    )
    for name, digest in b["runtime_hashes"].items():
        assert sha(runtime / name) == digest, "Runtime source changed: " + name
    uuid, lock = choose_gpu(b["gpu"], b["lock_root"])
    env = os.environ.copy()
    # Isolate task-specific overrides from unrelated work on a shared server.
    for key in list(env):
        if (
            key.startswith(("MICRODUCK_", "DESK_", "H2_"))
            and key != "MICRODUCK_JOB_DIR"
        ):
            env.pop(key)
    env.update(
        CUDA_VISIBLE_DEVICES=uuid,
        WANDB_MODE="disabled",
        OMP_NUM_THREADS="4",
        OPENBLAS_NUM_THREADS="1",
        PYTHONUNBUFFERED="1",
        MUJOCO_GL="egl",
    )
    worker = runtime / "basketball_worker.py"
    records = {}
    progress = []
    try:
        for phase, mode, checkpoint in [
            ("baseline", "evaluate", b["checkpoint"]),
            ("training", "train", b["checkpoint"]),
            ("candidate", "evaluate", str(root / "training/checkpoint.pt")),
        ]:
            output = root / phase
            output.mkdir(exist_ok=False)
            argv = [
                sys.executable,
                str(worker),
                mode,
                "--binding",
                str(binding_path),
                "--source-repo",
                b["source_repo"],
                "--checkpoint",
                checkpoint,
                "--output",
                str(output),
                "--learning-rate",
                str(rate),
                "--iterations",
                str(iterations),
                "--suite",
                "development",
            ]
            if phase == "training" and action_rate_weight is not None:
                argv += ["--action-rate-weight", str(action_rate_weight)]
            progress.append({"phase": phase, "started": time.time()})
            save(
                root / "progress.json",
                {
                    "phase": phase,
                    "gpu_uuid": uuid,
                    "elapsed_seconds": time.time() - started,
                    "completed_phases": list(records),
                },
            )
            save(output / "command.json", {"argv": argv, "gpu_uuid": uuid})
            with (output / "worker.log").open("wb") as log:
                proc = subprocess.run(
                    argv,
                    cwd=b["source_repo"],
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            if proc.returncode:
                raise RuntimeError(
                    phase + " failed; inspect " + phase + "/worker.log; no retry"
                )
            record = json.loads((output / "result.json").read_text())
            assert record["status"] == "PASS"
            if phase == "training":
                assert record["actual_ppo_updates"] == iterations and all(
                    record["restore_checks"].values()
                )
                assert record["actor_trainable_max_change"] > 0
                assert all(x == rate for x in record["learning_rates_applied"])
            else:
                assert all(r["policy_and_normalizer_unchanged"] for r in record["rows"])
            records[phase] = record
            progress[-1]["elapsed_seconds"] = time.time() - progress[-1]["started"]
        assert (
            records["candidate"]["parent_sha256"]
            == records["training"]["checkpoint_sha256"]
        )
        assert sha(b["checkpoint"]) == b["checkpoint_sha256"], (
            "Original checkpoint was modified"
        )
        before = records["baseline"]
        after = records["candidate"]
        train = records["training"]
        result = {
            "schema_version": 1,
            "kind": "basketball_train_evaluate",
            "status": "PASS",
            "new_training": True,
            "new_robot_evaluation": True,
            "task_id": 1,
            "metric_definition": "first_episode_survival_10_seconds",
            "baseline": {
                k: before[k] for k in ["survivors", "episodes", "survival_fraction"]
            },
            "candidate": {
                k: after[k] for k in ["survivors", "episodes", "survival_fraction"]
            },
            "difference_pp": 100
            * (after["survival_fraction"] - before["survival_fraction"]),
            "actual_ppo_updates": train["actual_ppo_updates"],
            "new_transitions": train["new_transitions"],
            "learning_rates_applied": train["learning_rates_applied"],
            "action_rate_weight_applied": train["action_rate_weight_applied"],
            "restore_checks": train["restore_checks"],
            "actor_trainable_max_change": train["actor_trainable_max_change"],
            "source_checkpoint_sha256": b["checkpoint_sha256"],
            "candidate_checkpoint_sha256": train["checkpoint_sha256"],
            "original_checkpoint_unchanged": True,
            "binding_sha256": binding_sha,
            "gpu_uuid": uuid,
            "gpu_job_seconds": time.time() - started,
            "phases": progress,
            "evaluation_seeds": b["task"]["evaluation"]["development_seeds"],
            "interpretation": "Engineering acceptance only. Small paired evaluation is not evidence of a stable training benefit.",
            "artifacts": [],
        }
        for p in sorted(root.rglob("*")):
            if (
                p.is_file()
                and len(p.relative_to(root).parts) > 1
                and p.suffix in (".json", ".log", ".pt")
                and p.name
                not in (
                    "request.json",
                    "worker.py",
                    "supervisor.log",
                    "stdout.log",
                    "status.json",
                    "result.json",
                )
            ):
                if p.stat().st_size <= 32 * 1024 * 1024:
                    result["artifacts"].append(
                        {
                            "name": str(p.relative_to(root)),
                            "bytes": p.stat().st_size,
                            "sha256": sha(p),
                        }
                    )
        # Include per-phase result JSON, while excluding this root result and supervisor files.
        for phase in records:
            p = root / phase / "result.json"
            result["artifacts"].append(
                {
                    "name": str(p.relative_to(root)),
                    "bytes": p.stat().st_size,
                    "sha256": sha(p),
                }
            )
        save(root / "result.json", result)
        save(
            root / "progress.json",
            {
                "phase": "complete",
                "gpu_uuid": uuid,
                "elapsed_seconds": time.time() - started,
            },
        )
        print(
            "PIPELINE_PASS",
            json.dumps(
                {
                    k: result[k]
                    for k in [
                        "actual_ppo_updates",
                        "new_transitions",
                        "baseline",
                        "candidate",
                        "difference_pp",
                    ]
                }
            ),
            flush=True,
        )
    finally:
        lock.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--binding", required=True)
    p.add_argument("--binding-sha", required=True)
    p.add_argument("--iterations", type=int, required=True)
    p.add_argument("--learning-rate", type=float, required=True)
    p.add_argument("--action-rate-weight", type=float)
    a = p.parse_args()
    root = Path(os.environ["MICRODUCK_JOB_DIR"])
    try:
        run(
            a.binding,
            a.binding_sha,
            a.iterations,
            a.learning_rate,
            root,
            a.action_rate_weight,
        )
    except Exception as exc:
        save(
            root / "pipeline_error.json", {"error": str(exc), "automatic_retry": False}
        )
        raise
