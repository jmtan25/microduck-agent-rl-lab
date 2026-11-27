"""Standalone deadline supervisor; copied verbatim to configured SSH hosts.

Only trusted adapter commands reach this worker after a hashed card is approved.
It is independent of the HTTP/SSH connection. No shell or automatic retry.
"""

import json, os, signal, subprocess, sys, time
from pathlib import Path


def atomic(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def supervise(root):
    root = Path(root)
    req = json.loads((root / "request.json").read_text())
    start = time.time()
    proc = None
    status = {
        "status": "running",
        "started": start,
        "deadline": start + req["timeout_seconds"],
        "pid": os.getpid(),
    }

    def stop(*_):
        (root / "cancel").touch()

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    atomic(root / "status.json", status)
    try:
        with (root / "stdout.log").open("wb") as log:
            proc = subprocess.Popen(
                req["argv"],
                cwd=req["cwd"],
                env={
                    **os.environ,
                    **req.get("env", {}),
                    "MICRODUCK_JOB_DIR": str(root),
                },
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            monotonic_start = time.monotonic()
            reason = None
            while proc.poll() is None:
                if (root / "cancel").exists():
                    reason = "cancelled"
                    break
                if time.monotonic() - monotonic_start >= req["timeout_seconds"]:
                    reason = "timed_out"
                    break
                time.sleep(0.1)
            if reason:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    proc.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait()
            status.update(
                status=reason or ("completed" if proc.returncode == 0 else "failed"),
                exit_code=proc.returncode,
            )
            result = root / "result.json"
            if result.exists():
                if result.stat().st_size > 1024 * 1024:
                    raise ValueError("Result exceeds 1 MiB contract")
                status["output"] = json.loads(
                    result.read_text(),
                    parse_constant=lambda _: (_ for _ in ()).throw(
                        ValueError("Non-finite result rejected")
                    ),
                )
    except Exception as exc:
        status.update(status="failed", error=str(exc)[:1000])
    finally:
        if proc:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        status["elapsed_seconds"] = time.time() - start
        status["finished"] = time.time()
        atomic(root / "status.json", status)


if __name__ == "__main__":
    supervise(sys.argv[1])
