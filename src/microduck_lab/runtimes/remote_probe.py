"""Read-only metadata probe. Never imports torch/mjlab or creates a CUDA context."""

import hashlib, importlib.metadata, json, platform, subprocess, sys
from pathlib import Path


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def probe(d):
    source = Path(d["source_repo"])
    checkpoint = Path(d["checkpoint"])
    errors = []
    files = {}
    if not (source / "src/mjlab_microduck/basketball_finetune.py").is_file():
        errors.append("Missing basketball continuation module")
    if checkpoint.is_file():
        files["checkpoint"] = {
            "bytes": checkpoint.stat().st_size,
            "sha256": sha(checkpoint),
        }
    else:
        errors.append("Missing source checkpoint")
    versions = {}
    for name in [
        "torch",
        "mjlab",
        "mujoco",
        "mujoco-warp",
        "warp-lang",
        "rsl-rl-lib",
        "onnxruntime",
        "numpy",
        "better-actuator-models",
    ]:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
            errors.append("Missing package: " + name)
    expected = {
        "torch": "2.9.1",
        "mjlab": "1.3.0",
        "mujoco": "3.10.0",
        "mujoco-warp": "3.8.1",
        "warp-lang": "1.12.0",
        "rsl-rl-lib": "5.0.1",
    }
    for k, v in expected.items():
        if versions[k] and versions[k].split("+")[0] != v:
            errors.append("Unvalidated package version: " + k + " " + versions[k])
    if sys.version_info[:2] != (3, 12):
        errors.append("Basketball runtime requires Python3.12")
    if platform.system() != "Linux":
        errors.append("GPU runtime supports Linux only")
    try:
        gpus = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,uuid,name,memory.total,memory.used,driver_version",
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
    except Exception:
        errors.append("NVIDIA driver metadata unavailable")
        gpus = ""
        processes = ""
    hashes = {}
    for p in sorted((source / "src").rglob("*")):
        if (
            p.is_file()
            and "__pycache__" not in p.parts
            and p.suffix not in (".pyc", ".pyo")
        ):
            hashes[str(p.relative_to(source))] = sha(p)
    return {
        "ready": not errors,
        "errors": errors,
        "python": sys.executable,
        "python_version": platform.python_version(),
        "source_repo": str(source),
        "checkpoint": str(checkpoint),
        "assets": files,
        "source_hashes": hashes,
        "packages": versions,
        "gpu_metadata_csv": gpus,
        "compute_processes_csv": processes,
        "home": str(Path.home()),
        "gpu_compute_started": False,
    }


if __name__ == "__main__":
    print(json.dumps(probe(json.load(sys.stdin)), ensure_ascii=False))
