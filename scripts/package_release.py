"""Allowlisted source release; runtime data and private research directories are excluded."""

import hashlib, json, zipfile, re
from pathlib import Path

root = Path(__file__).absolute().parents[1]
allowed = [
    "README.md",
    "LICENSE",
    "NOTICE",
    "CONTRIBUTING.md",
    "SECURITY.md",
    "pyproject.toml",
    "Start.command",
    "ConnectGPU.command",
    ".gitignore",
    "src",
    "site",
    "tests",
    "docs",
    "examples",
    "scripts",
    ".github",
]
paths = []
for name in allowed:
    p = root / name
    paths.extend([p] if p.is_file() else [f for f in p.rglob("*") if f.is_file()])
paths = sorted(
    p
    for p in paths
    if not any(part == "__pycache__" or part.endswith(".egg-info") for part in p.parts)
    and p.suffix not in (".pyc", ".sqlite3", ".pt", ".onnx", ".hbm", ".npz")
    and ".DS_Store" != p.name
)
for p in paths:
    if p.suffix in (
        ".py",
        ".json",
        ".md",
        ".txt",
        ".html",
        ".js",
        ".css",
        ".yml",
        ".toml",
    ):
        text = p.read_text()
        if p.name == "package_release.py":
            continue
        for needle in ["sk-proj-", "BEGIN OPENSSH PRIVATE KEY"]:
            if needle in text:
                raise SystemExit(
                    "Private content marker in "
                    + str(p.relative_to(root))
                    + ": "
                    + needle
                )
        if re.search(r"/Users/[a-zA-Z][a-zA-Z0-9_-]*/", text):
            raise SystemExit("Private home path in " + str(p.relative_to(root)))
out = root / "dist"
out.mkdir(exist_ok=True)
manifest = {
    str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths
}
archive = out / "microduck-agent-rl-lab-0.3.0.zip"
with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
    for p in paths:
        z.write(p, "microduck-agent-rl-lab/" + str(p.relative_to(root)))
    z.writestr(
        "microduck-agent-rl-lab/RELEASE_MANIFEST.json",
        json.dumps(manifest, indent=2) + "\n",
    )
(out / "SHA256SUMS").write_text(
    hashlib.sha256(archive.read_bytes()).hexdigest() + "  " + archive.name + "\n"
)
print(str(archive))
print(str(len(paths)) + " source files; " + str(archive.stat().st_size) + " bytes")
