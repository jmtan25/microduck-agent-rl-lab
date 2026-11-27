"""Managed LightNav service lifetime; no detached server survives the job."""

from pathlib import Path
import os, socket, subprocess, sys, time


def run(profile, values, output):
    root = Path(profile["lightnav_root"])
    sys.path.insert(0, str(root / "mujoco_demo"))
    sys.path.insert(0, profile["lesson_root"])
    from lightnav_lesson import build_scenes, run_episode
    import numpy as np

    np.random.seed(values["seed"])
    port = profile["model_port"]
    # Never attach to or stop an unrelated listener.
    with socket.socket() as probe:
        probe.settimeout(0.5)
        if probe.connect_ex(("127.0.0.1", port)) == 0:
            raise RuntimeError("Configured model port is occupied; choose another port")
    ready = output / "model.ready"
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", VLN_KV_CACHE_GIB="2")
    argv = [
        str(Path(profile["model_env"]) / "bin/lightnav-serve"),
        "--task",
        "vln",
        "--backend",
        "vllm_local",
        "--model_path",
        profile["model_path"],
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--gpu_memory_utilization",
        str(profile["gpu_memory_utilization"]),
        "--max_batch_size",
        "1",
        "--ready_file",
        str(ready),
    ]
    with (output / "model-service.log").open("wb") as log:
        proc = subprocess.Popen(
            argv,
            cwd=root,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
        )
        try:
            deadline = time.monotonic() + 480
            while not ready.exists():
                if proc.poll() is not None:
                    raise RuntimeError("LightNav service exited before readiness")
                if time.monotonic() > deadline:
                    raise TimeoutError("LightNav readiness timed out")
                time.sleep(0.5)
            scenes = build_scenes(output / "scenes")
            scene = values["scene"]
            report, _ = run_episode(
                scene,
                scenes[scene],
                Path(profile["robot_model"]),
                Path(profile["walking_policy"]),
                f"ws://127.0.0.1:{port}",
                output,
                seconds=values["seconds"],
            )
            if report.get("prediction_count", 0) <= 0:
                raise RuntimeError("No navigation model prediction was observed")
            return report
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
