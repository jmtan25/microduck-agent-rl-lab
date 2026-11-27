"""Register shipped task recipes against a user's own SSH environment."""

from pathlib import Path
import hashlib, json, re, time
from .connection import ssh, install_files, verify_transport
from .executor import Executor, fingerprint
from .runtimes.task_recipes import TASKS, validate_profile, parameters, profile_example

RUNTIMES = (
    "task_recipes.py",
    "task_worker.py",
    "task_training.py",
    "navigation_worker.py",
    "basketball_pipeline.py",
)


def write_profiles(directory):
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    values = {
        1: {
            "python": "/srv/microduck/basketball/.venv/bin/python",
            "source_repo": "/srv/microduck/basketball/vendor/basketball-release",
            "checkpoint": "/srv/microduck/basketball/artifacts/basketball/checkpoint.pt",
        }
    }
    values.update({task: profile_example(task) for task in TASKS})
    destinations = [root / f"task-{task:02}.local.json" for task in values]
    if any(p.exists() for p in destinations):
        raise ValueError("Profile exists; refusing to overwrite your configuration")
    for (task, value), path in zip(values.items(), destinations):
        path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
        path.chmod(0o600)
    return {
        "profiles": [str(p) for p in destinations],
        "next": "Edit paths for your servers, then use connect --task N --profile FILE --host SSH_ALIAS.",
    }


def connect_task(config, host, profile, remote_root=None, gpu="auto", port=8768):
    p = validate_profile(profile)
    task = p["task_id"]
    if not re.fullmatch(r"(auto|[0-9]+|GPU-[A-Za-z0-9-]+)", gpu):
        raise ValueError("Invalid GPU selection")
    home = ssh(
        host,
        "python3",
        "import json; from pathlib import Path; print(json.dumps({'home':str(Path.home())}))",
    )["home"]
    base = Path(remote_root or home + "/.local/share/microduck-agent-rl-lab")
    if not base.is_absolute():
        raise ValueError("Remote root must be absolute")
    runtimes = Path(__file__).parent / "runtimes"
    files = {name: (runtimes / name).read_bytes() for name in RUNTIMES}
    hashes = {name: hashlib.sha256(value).hexdigest() for name, value in files.items()}
    stage = (
        base
        / "runtimes"
        / fingerprint({"profile": p, "runtimes": hashes, "gpu": gpu})[:20]
    )
    install_files(host, stage, files)
    code = "import sys,json; x=json.load(sys.stdin); sys.path.insert(0,x['runtime']); from task_worker import probe; print(json.dumps(probe(x['profile'])))"
    probe = ssh(
        host, p["python"], code, {"runtime": str(stage), "profile": p}, timeout=600
    )
    if not probe["ready"]:
        raise RuntimeError("Preflight: " + "; ".join(probe["errors"]))
    binding = {
        "profile": p,
        "input_hashes": probe["input_hashes"],
        "runtime_hashes": hashes,
        "gpu": gpu,
        "lock_root": str(base / "locks"),
    }
    data = json.dumps(binding, sort_keys=True, ensure_ascii=False, indent=2).encode()
    digest = hashlib.sha256(data).hexdigest()
    # Bindings include source hashes, so reconnecting after changes gets a new immutable directory.
    stage = base / "runtimes" / digest[:20]
    install_files(host, stage, {**files, "binding.json": data})
    records = config.data_dir / "connections"
    records.mkdir(exist_ok=True)
    local = records / (digest + "-binding.json")
    local.write_bytes(data)
    local.chmod(0o600)
    stem = TASKS[task]["slug"] + "-" + fingerprint({"host": host, "profile": p})[:10]
    adapters = []
    for operation in p["operations"]:
        schema = parameters(task, operation)
        argv = [
            p["python"],
            str(stage / "task_worker.py"),
            "--binding",
            str(stage / "binding.json"),
            "--binding-sha",
            digest,
            "--operation",
            operation,
        ]
        for name in schema["properties"]:
            argv.extend(["--" + name.replace("_", "-"), "{" + name + "}"])
        a = dict(
            id=stem + "-" + operation,
            task_id=task,
            title=TASKS[task]["title"] + " · " + operation,
            transport="ssh",
            host=host,
            python=p["python"],
            remote_root=str(base / "jobs"),
            cwd=p.get("source_repo", p.get("playground_root", p.get("lightnav_root"))),
            argv=argv,
            parameters=schema,
            max_seconds=7200,
            gpus=0 if task == 7 else 1,
            source_files=[str(local)],
            review_after_completion=True,
            collect_artifacts=True,
            result_contract="microduck_task_workflow: actual task report, parameters, per-phase JSON and SHA-256 verified artifacts",
        )
        Executor._validate_adapter(a)
        adapters.append(a)
    transport = verify_transport(config, adapters[0])
    from .store import Store

    if (config.data_dir / "state.sqlite3").exists() and Store(
        config.data_dir / "state.sqlite3"
    ).active_experiments():
        raise RuntimeError("Active job exists; registration deferred")
    path = config.data_dir / "config.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    identities = {a["id"] for a in adapters}
    old["adapters"] = [
        a for a in old.get("adapters", []) if a["id"] not in identities
    ] + adapters
    old["connections"] = [
        c for c in old.get("connections", []) if c.get("id") != stem
    ] + [
        dict(
            id=stem,
            task_id=task,
            host=host,
            checked_at=time.time(),
            status="connected",
            gpu_compute_started=False,
            binding_sha256=digest,
        )
    ]
    temp = path.with_suffix(".new")
    temp.write_text(json.dumps(old, ensure_ascii=False, indent=2))
    temp.chmod(0o600)
    temp.replace(path)
    from urllib.request import Request, urlopen

    reloaded = False
    try:
        req = Request(
            f"http://127.0.0.1:{port}/api/config/reload",
            data=b"{}",
            headers={
                "Authorization": "Bearer " + config.token,
                "Content-Type": "application/json",
            },
        )
        with urlopen(req, timeout=10) as response:
            reloaded = json.load(response).get("reloaded", False)
    except OSError:
        pass
    return dict(
        connected=True,
        task_id=task,
        adapter_ids=sorted(identities),
        ssh_cpu_transport=transport,
        gpu_compute_started=False,
        reload_succeeded=reloaded,
        restart_required=not reloaded,
        binding_sha256=digest,
    )
