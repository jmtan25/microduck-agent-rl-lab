"""One-command SSH setup, read-only diagnosis and atomic backend registration."""

import base64, hashlib, json, re, shlex, subprocess, time
from pathlib import Path
from .config import Config
from .contracts import obj
from .executor import Executor, fingerprint


def ssh(host, python, code, payload=None, timeout=60):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.@-]{0,200}", host):
        raise ValueError(
            "Invalid SSH alias; configure keys/port/ProxyJump in ~/.ssh/config"
        )
    r = subprocess.run(
        [
            "ssh",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            host,
            shlex.join([python, "-c", code]),
        ],
        input=json.dumps(payload or {}),
        text=True,
        capture_output=True,
        timeout=timeout,
    )
    if r.returncode:
        raise RuntimeError("SSH operation failed: " + r.stderr[-1500:])
    return json.loads(r.stdout)


def install_files(host, root, files):
    code = """import json,sys,base64,hashlib; from pathlib import Path
x=json.load(sys.stdin); root=Path(x['root']); root.mkdir(parents=True,exist_ok=True,mode=448)
for name,item in x['files'].items():
 if '/' in name or name in ('.','..'):raise ValueError('Invalid staged name')
 data=base64.b64decode(item['data']); assert hashlib.sha256(data).hexdigest()==item['sha256']
 p=root/name
 if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()!=item['sha256']:raise ValueError('Refusing to replace changed runtime file')
 if not p.exists():p.write_bytes(data)
print(json.dumps({'installed':True}))"""
    payload = {
        "root": str(root),
        "files": {
            n: {
                "data": base64.b64encode(b).decode(),
                "sha256": hashlib.sha256(b).hexdigest(),
            }
            for n, b in files.items()
        },
    }
    return ssh(host, "python3", code, payload)


def connect(
    config,
    host,
    root=None,
    profile=None,
    remote_root=None,
    gpu="auto",
    bootstrap=False,
    port=8768,
    asset_cache=None,
    uv_binary=None,
    uv_cache=None,
):
    if not re.fullmatch(r"(auto|[0-9]+|GPU-[A-Za-z0-9-]+)", gpu):
        raise ValueError("GPU must be auto, an index or UUID")
    home = ssh(
        host,
        "python3",
        "import json; from pathlib import Path; print(json.dumps({'home':str(Path.home())}))",
    )["home"]
    base = Path(remote_root or home + "/.local/share/microduck-agent-rl-lab")
    if not base.is_absolute():
        raise ValueError("Remote root must be absolute")
    runtime_dir = Path(__file__).parent / "runtimes"
    if bootstrap:
        target = str(root or base / "basketball")
        if asset_cache:
            from .runtimes.bootstrap_basketball import ASSETS

            for name, digest in ASSETS.items():
                local = Path(asset_cache) / name
                if not local.is_file():
                    if name == "bam.tar.gz":
                        continue
                    raise ValueError("Asset cache missing " + name)
                if hashlib.sha256(local.read_bytes()).hexdigest() != digest:
                    raise ValueError("Asset cache digest mismatch: " + name)
                upload_file(
                    host,
                    local,
                    str(Path(target) / "artifacts/basketball" / name),
                    digest,
                )
        files = {
            "bootstrap_basketball.py": (
                runtime_dir / "bootstrap_basketball.py"
            ).read_bytes()
        }
        bootstrap_root = (
            base
            / "setup"
            / fingerprint({n: hashlib.sha256(b).hexdigest() for n, b in files.items()})[
                :16
            ]
        )
        install_files(host, bootstrap_root, files)
        # Stream installation output into a private log; never starts a GPU task.
        log_path = config.data_dir / "bootstrap.log"
        bootstrap_argv = [
            "python3",
            str(bootstrap_root / "bootstrap_basketball.py"),
            target,
        ]
        if uv_binary:
            bootstrap_argv += ["--uv", uv_binary]
        if uv_cache:
            bootstrap_argv += ["--cache-dir", uv_cache]
        command = shlex.join(bootstrap_argv)
        with log_path.open("wb") as log:
            result = subprocess.run(
                [
                    "ssh",
                    "-o",
                    "BatchMode=yes",
                    "-o",
                    "ConnectTimeout=10",
                    host,
                    command,
                ],
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=2400,
            )
        if result.returncode:
            raise RuntimeError("Bootstrap failed; inspect " + str(log_path))
        profile = ssh(
            host,
            "python3",
            "import json,sys; from pathlib import Path; print((Path(json.load(sys.stdin)['root'])/'bootstrap-result.json').read_text())",
            {"root": target},
        )
    if profile is None:
        if not root:
            raise ValueError("Provide --root, --profile or --bootstrap")
        root = Path(root)
        profile = {
            "python": str(root / ".venv/bin/python"),
            "source_repo": str(root / "vendor/basketball-release"),
            "checkpoint": str(root / "artifacts/basketball/checkpoint.pt"),
        }
    for key in ("python", "source_repo", "checkpoint"):
        if (
            not isinstance(profile.get(key), str)
            or not Path(profile[key]).is_absolute()
        ):
            raise ValueError("Profile " + key + " must be an absolute remote path")
    probe_code = (runtime_dir / "remote_probe.py").read_text()
    probe = ssh(host, profile["python"], probe_code, profile, timeout=90)
    public_probe = {
        k: v for k, v in probe.items() if k not in ("source_hashes", "home")
    }
    record_id = (
        "basketball-"
        + hashlib.sha256((host + "\0" + profile["source_repo"]).encode()).hexdigest()[
            :10
        ]
    )
    records = config.data_dir / "connections"
    records.mkdir(exist_ok=True)
    (records / (record_id + "-probe.json")).write_text(
        json.dumps(probe, ensure_ascii=False, indent=2)
    )
    if not probe["ready"]:
        raise RuntimeError("Remote preflight failed: " + "; ".join(probe["errors"]))
    files = {
        n: (runtime_dir / n).read_bytes()
        for n in ("basketball_worker.py", "basketball_pipeline.py")
    }
    hashes = {n: hashlib.sha256(b).hexdigest() for n, b in files.items()}
    task = {
        "task_id": "Mjlab-Basketball-MicroDuck",
        "num_envs": 64,
        "train_seed": 42,
        "action_rate_weight": -0.2,
        "command_scale": 1.0,
        "episode_seconds": 10.0,
        "push_interval_s": [1.5, 3.0],
        "actor_observations": 61,
        "actions": 14,
        "ball_hold": 0.0,
        "evaluation": {
            "num_envs": 64,
            "horizon_seconds": 10.0,
            "development_seeds": [271101, 271102],
            "heldout_seeds": [271201, 271202],
            "first_episode_only": True,
            "deterministic_policy": True,
            "normalizer_frozen": True,
        },
    }
    binding = {k: profile[k] for k in ("source_repo", "checkpoint")}
    binding.update(
        checkpoint_sha256=probe["assets"]["checkpoint"]["sha256"],
        source_hashes=probe["source_hashes"],
        runtime_hashes=hashes,
        task=task,
        gpu=gpu,
        lock_root=str(base / "locks"),
    )
    data = json.dumps(binding, sort_keys=True, ensure_ascii=False, indent=2).encode()
    binding_sha = hashlib.sha256(data).hexdigest()
    stage = base / "runtimes" / binding_sha[:20]
    files["binding.json"] = data
    install_files(host, stage, files)
    local_binding = records / (record_id + "-" + binding_sha[:20] + "-binding.json")
    local_binding.write_bytes(data)
    adapter = {
        "id": record_id,
        "task_id": 1,
        "title": "篮球：基线评测 → PPO续训 → 候选评测",
        "transport": "ssh",
        "host": host,
        "python": profile["python"],
        "remote_root": str(base / "jobs"),
        "cwd": profile["source_repo"],
        "argv": [
            profile["python"],
            str(stage / "basketball_pipeline.py"),
            "--binding",
            str(stage / "binding.json"),
            "--binding-sha",
            binding_sha,
            "--iterations",
            "{iterations}",
            "--learning-rate",
            "{learning_rate}",
            "--action-rate-weight",
            "{action_rate_weight}",
        ],
        "parameters": obj(
            {
                "iterations": {
                    "type": "integer",
                    "enum": [5, 10, 20, 50],
                    "minimum": 5,
                    "maximum": 50,
                },
                "action_rate_weight": {
                    "type": "number",
                    "minimum": -2,
                    "maximum": 0,
                    "default": -0.2,
                },
                "learning_rate": {
                    "type": "number",
                    "enum": [1e-6, 5e-6, 1e-5, 2e-5, 3e-5],
                    "minimum": 1e-6,
                    "maximum": 3e-5,
                },
            }
        ),
        "max_seconds": 3600,
        "gpus": 1,
        "source_files": [str(local_binding)],
        "review_after_completion": True,
        "collect_artifacts": True,
        "result_contract": "basketball_train_evaluate: actual PPO updates, restore audit, new checkpoint hash, frozen baseline/candidate scores. Engineering smoke does not establish improvement.",
    }
    Executor._validate_adapter(adapter)
    transport = verify_transport(config, adapter)
    path = config.data_dir / "config.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    old["adapters"] = [a for a in old.get("adapters", []) if a["id"] != record_id] + [
        adapter
    ]
    connection = {
        "id": record_id,
        "host": host,
        "task_id": 1,
        "checked_at": time.time(),
        "status": "connected_gpu_unverified",
        "packages": probe["packages"],
        "gpu_metadata_csv": probe["gpu_metadata_csv"],
        "gpu_compute_started": False,
        "binding_sha256": binding_sha,
    }
    old["connections"] = [
        c for c in old.get("connections", []) if c["id"] != record_id
    ] + [connection]
    # Never change a live adapter while its operation is in flight.
    from .store import Store

    if (config.data_dir / "state.sqlite3").exists():
        if Store(config.data_dir / "state.sqlite3").active_experiments():
            raise RuntimeError(
                "Active/uncertain job exists; connection prepared but registration deferred"
            )
    tmp = path.with_suffix(".new")
    tmp.write_text(json.dumps(old, ensure_ascii=False, indent=2))
    tmp.chmod(0o600)
    tmp.replace(path)
    reload_ok = False
    from urllib.request import Request, urlopen
    from urllib.error import HTTPError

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
            reload_ok = json.load(response).get("reloaded", False)
    except HTTPError as exc:
        exc.close()
    except OSError:
        pass
    return {
        "adapter_id": record_id,
        "connected": True,
        "ssh_cpu_transport": transport,
        "gpu_compute_started": False,
        "reload_succeeded": reload_ok,
        "restart_required": not reload_ok,
        "preflight": public_probe,
        "binding_sha256": binding_sha,
        "next": "Run a Coach request to draft a reviewed GPU acceptance card; no GPU task was launched by connect.",
    }


def verify_transport(config, target):
    """Run one real SSH CPU job through the same supervisor and artifact path."""
    import tempfile
    from .store import Store

    adapter_id = target["id"]
    stage = Path(target["argv"][1]).parent
    source = b"""import json,os\nfrom pathlib import Path\np=Path(os.environ['MICRODUCK_JOB_DIR'])\np.joinpath('result.json').write_text(json.dumps({'kind':'ssh_cpu_transport','gpu_compute_started':False,'message':'Remote supervisor and return path verified'}))\n"""
    install_files(target["host"], stage, {"cpu_transport.py": source})
    with tempfile.TemporaryDirectory(prefix="microduck-transport-") as temp:
        local = Config.load(temp)
        a = {k: target[k] for k in ("host", "python", "cwd")}
        a.update(
            id="ssh-cpu-check",
            task_id=1,
            title="SSH CPU transport acceptance",
            transport="ssh",
            remote_root=str(Path(target["remote_root"]).parent / "connection-checks"),
            argv=[target["python"], str(stage / "cpu_transport.py")],
            parameters=obj({}),
            max_seconds=20,
            gpus=0,
        )
        local.adapters = [a]
        store = Store(Path(temp) / "state.sqlite3")
        executor = Executor(local, store)
        try:
            r = store.create_run(
                1, "inspect", "cpu", "SSH supervisor transport check; no GPU"
            )
            exp = executor.draft(
                r["id"],
                a["id"],
                {},
                "Does the remote supervisor return real results?",
                "Register only after pass",
                "Stop at20 seconds",
                20,
            )
            executor.approve(exp["id"], exp["sha"])
            deadline = time.monotonic() + 60
            while time.monotonic() < deadline:
                final = store.experiment(exp["id"])
                if final["status"] not in ("launching", "running", "unknown"):
                    break
                time.sleep(0.5)
            if (
                final["status"] != "completed"
                or final["result"].get("output", {}).get("kind") != "ssh_cpu_transport"
            ):
                raise RuntimeError(
                    "Remote CPU transport did not complete: " + final["status"]
                )
            result = {
                "passed": True,
                "gpu_compute_started": False,
                "job_id": exp["id"],
                "elapsed_seconds": final["result"]["elapsed_seconds"],
            }
            (
                config.data_dir / "connections" / (adapter_id + "-transport.json")
            ).write_text(json.dumps(result, indent=2))
            return result
        finally:
            executor.close()


def upload_file(host, local, remote, digest):
    current = ssh(
        host,
        "python3",
        "import json,sys,hashlib; from pathlib import Path; p=Path(json.load(sys.stdin)['path']); print(json.dumps({'exists':p.exists(),'sha256':hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None}))",
        {"path": remote},
    )
    if current["exists"]:
        if current["sha256"] != digest:
            raise ValueError("Remote asset exists with a different hash")
        return

    code = """import hashlib,sys
from pathlib import Path
p=Path(sys.argv[1]); expected=sys.argv[2]; p.parent.mkdir(parents=True,exist_ok=True)
tmp=p.with_suffix(p.suffix+'.upload'); h=hashlib.sha256()
with tmp.open('wb') as f:
 for chunk in iter(lambda:sys.stdin.buffer.read(1048576),b''):
  h.update(chunk); f.write(chunk)
if h.hexdigest()!=expected:
 tmp.unlink(); raise ValueError('Upload checksum mismatch')
if p.exists() and hashlib.sha256(p.read_bytes()).hexdigest()!=expected:
 tmp.unlink(); raise ValueError('Refusing to replace different asset')
tmp.replace(p)
"""
    with Path(local).open("rb") as source:
        r = subprocess.run(
            [
                "ssh",
                "-o",
                "BatchMode=yes",
                "-o",
                "ConnectTimeout=10",
                host,
                shlex.join(["python3", "-c", code, remote, digest]),
            ],
            stdin=source,
            capture_output=True,
            timeout=300,
        )
    if r.returncode:
        raise RuntimeError(
            "Verified asset upload failed: " + r.stderr.decode(errors="replace")[-500:]
        )
