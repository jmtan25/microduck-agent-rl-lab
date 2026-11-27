"""Prepare a fresh, user-owned basketball environment. No GPU calls.

Downloads public assets at fixed revisions, verifies SHA256, installs uv.lock.
"""

import hashlib, json, os, platform, shutil, subprocess, tarfile, urllib.request, zipfile
from pathlib import Path

REV = "6e61a733aeff338bdd352148819bc99cf9a51491"
BAM_REV = "62bd8ce12154340be97e06f7f41a0ca8f116d967"
ASSETS = {
    "bam.tar.gz": "71e3b7f3a791c9577b934cb13154509892341b0006414d922fca0ace53cb8371",
    "source.tar.gz": "9cd29c21a8d6ae4edce7b4f4e9d0e9e05a3a153a90923f016ba474d9163f9a27",
    "checkpoint.pt": "57a322eff092cb71e7cba831791232f0cc4fd45ede0441cad6d87813b0033e41",
}


def sha(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(1024 * 1024), b""):
            h.update(b)
    return h.hexdigest()


def download(url, p, digest):
    if p.exists():
        if sha(p) == digest:
            return
        raise ValueError("Cached asset hash mismatch: " + str(p))
    tmp = p.with_suffix(".download")
    with urllib.request.urlopen(url, timeout=60) as source, tmp.open("wb") as out:
        shutil.copyfileobj(source, out)
    if sha(tmp) != digest:
        tmp.unlink()
        raise ValueError("Download digest mismatch")
    tmp.replace(p)


def prepare(root, uv_binary=None, cache_dir=None):
    root = Path(root).expanduser().absolute()
    root.mkdir(parents=True, exist_ok=True)
    if platform.system() != "Linux" or platform.machine() not in ("x86_64", "aarch64"):
        raise RuntimeError("Linux NVIDIA host required")
    if shutil.disk_usage(root).free < 15 * 1024**3:
        raise RuntimeError(
            "Need at least15 GiB free space for isolated dependencies/cache"
        )
    assets = root / "artifacts/basketball"
    assets.mkdir(parents=True, exist_ok=True)
    for name, digest in ASSETS.items():
        download(
            ("https://codeload.github.com/Rhoban/bam/tar.gz/" + BAM_REV)
            if name == "bam.tar.gz"
            else "https://huggingface.co/HannesVonEssen/microduck-basketball/resolve/"
            + REV
            + "/"
            + name,
            assets / name,
            digest,
        )
    source = root / "vendor/basketball-release"
    marker = root / "source-extracted.sha256"
    if source.exists() and (
        not marker.exists() or marker.read_text().strip() != ASSETS["source.tar.gz"]
    ):
        raise RuntimeError(
            "Existing source directory is not owned by this bootstrap; choose a new root"
        )
    if not source.exists():
        source.mkdir(parents=True)
        with tarfile.open(assets / "source.tar.gz") as tar:
            for member in tar.getmembers():
                target = (source / member.name).resolve()
                if (
                    not target.is_relative_to(source.resolve())
                    or member.issym()
                    or member.islnk()
                    or not (member.isfile() or member.isdir())
                ):
                    raise RuntimeError("Unsupported archive member")
            tar.extractall(source)
        marker.write_text(ASSETS["source.tar.gz"])
    uv = uv_binary or shutil.which("uv")
    if not uv and (Path.home() / ".local/bin/uv").is_file():
        uv = str(Path.home() / ".local/bin/uv")
    if uv_binary and not Path(uv_binary).is_file():
        raise ValueError("Configured uv binary is missing")
    if not uv:
        tools = root / "tools"
        tools.mkdir(exist_ok=True)
        meta = json.load(
            urllib.request.urlopen("https://pypi.org/pypi/uv/0.13.1/json", timeout=30)
        )
        arch = platform.machine()
        wheel = next(
            f
            for f in meta["urls"]
            if f["filename"].endswith(".whl")
            and "manylinux" in f["filename"]
            and arch in f["filename"]
        )
        archive = tools / wheel["filename"]
        download(wheel["url"], archive, wheel["digests"]["sha256"])
        with zipfile.ZipFile(archive) as z:
            target = next(n for n in z.namelist() if n == "uv/uv")
            uv = str(tools / "uv")
            Path(uv).write_bytes(z.read(target))
            Path(uv).chmod(0o700)
    env = os.environ.copy()
    env.update(
        UV_CACHE_DIR=str(cache_dir or root / "cache/uv"),
        UV_PYTHON_INSTALL_DIR=str(root / "tools/python"),
        UV_PROJECT_ENVIRONMENT=str(root / ".venv"),
    )
    # Export registry dependencies from the frozen upstream lock. The one Git
    # dependency is installed from a verified archive of the SAME commit; this
    # avoids reliance on long-lived git HTTPS sessions on university networks.
    bam = root / "vendor" / ("bam-" + BAM_REV)
    bam_marker = root / "bam-extracted.sha256"
    if bam.exists() and (
        not bam_marker.exists()
        or bam_marker.read_text().strip() != ASSETS["bam.tar.gz"]
    ):
        raise RuntimeError("Existing BAM directory is not owned by this bootstrap")
    if not bam.exists():
        vendor = root / "vendor"
        vendor.mkdir(exist_ok=True)
        with tarfile.open(assets / "bam.tar.gz") as tar:
            for member in tar.getmembers():
                target = (vendor / member.name).resolve()
                if (
                    not target.is_relative_to(vendor.resolve())
                    or member.issym()
                    or member.islnk()
                    or not (member.isfile() or member.isdir())
                ):
                    raise RuntimeError("Unsupported BAM archive member")
                if not member.name.startswith("bam-" + BAM_REV):
                    raise RuntimeError("Unexpected BAM archive root")
            tar.extractall(vendor)
        bam_marker.write_text(ASSETS["bam.tar.gz"])
    requirements = root / "registry-requirements.lock"
    subprocess.run(
        [
            uv,
            "export",
            "--frozen",
            "--no-dev",
            "--no-emit-project",
            "--no-emit-package",
            "better-actuator-models",
            "--output-file",
            str(requirements),
        ],
        cwd=source,
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    python = root / ".venv/bin/python"
    if not python.exists():
        subprocess.run(
            [uv, "venv", "--python", "3.12", str(root / ".venv")], env=env, check=True
        )
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(python),
            "--require-hashes",
            "--no-deps",
            "-r",
            str(requirements),
        ],
        env=env,
        check=True,
    )
    subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(python),
            "--no-deps",
            str(bam),
            str(source),
        ],
        env=env,
        check=True,
    )
    result = {
        "python": str(root / ".venv/bin/python"),
        "source_repo": str(source),
        "checkpoint": str(assets / "checkpoint.pt"),
        "gpu_compute_started": False,
        "source_revision": REV,
    }
    (root / "bootstrap-result.json").write_text(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("root")
    parser.add_argument("--uv")
    parser.add_argument("--cache-dir")
    args = parser.parse_args()
    print(json.dumps(prepare(args.root, args.uv, args.cache_dir)))
