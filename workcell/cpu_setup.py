"""Prepare a local simulation-only planner overlay from the user's phase-II checkout."""
import argparse
import hashlib
import json
from pathlib import Path
import os
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
MANIFEST = json.loads((ROOT / "phase2-source.json").read_text())


def checkout():
    value = os.environ.get("PHASE2_REPO")
    if not value:
        raise SystemExit("Set PHASE2_REPO to the authorized phase-II checkout. See docs/runbook.md.")
    repo = Path(value).expanduser().resolve()
    if not repo.is_dir():
        raise SystemExit(f"Phase-II directory does not exist: {repo}")
    if (repo / ".git").exists():
        head = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
        if head != MANIFEST["commit"]:
            raise SystemExit(f"Phase-II HEAD differs from the pinned commit {MANIFEST['commit']}.")
    for relative, expected in MANIFEST["files"].items():
        path = repo / relative
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Phase-II source differs from the pinned snapshot: {relative}")
    return repo


def overlay(repo):
    patch = ROOT/"cpu_backend.patch"
    work = ROOT/"cpu_env/runtime"
    work.mkdir(parents=True, exist_ok=True)
    identity = hashlib.sha256(patch.read_bytes() + MANIFEST["commit"].encode() + str(repo.resolve()).encode()).hexdigest()[:12]
    target = work/("src-"+identity)
    if target.is_dir():
        return target
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        package = Path(tmp)/"src"
        shutil.copytree(repo/"src", package, ignore=shutil.ignore_patterns("__pycache__", "*.egg-info", "*.pyc"))
        with patch.open("rb") as change:
            subprocess.run(["patch", "-s", "-p1", "-d", str(package)], stdin=change, check=True,
                           stdout=subprocess.DEVNULL)
        try:
            package.rename(target)
        except OSError:
            if not target.is_dir():
                raise
    return target


def interface_key(repo):
    digest = hashlib.sha256(str((ROOT/"cpu_env").resolve()).encode())
    interface = repo/"ros2/garbage_sorting_interfaces"
    for f in sorted(interface.rglob("*")):
        if f.is_file():
            digest.update(str(f.relative_to(interface)).encode())
            digest.update(f.read_bytes())
    for f in (ROOT/"cpu_env/pixi.lock", ROOT/"run_phase2_mac.sh"):
        digest.update(f.read_bytes())
    return digest.hexdigest()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["checkout", "overlay", "interface-key"])
    args = parser.parse_args()
    repo = checkout()
    if args.kind == "interface-key":
        print(interface_key(repo))
    else:
        print(repo if args.kind == "checkout" else overlay(repo))
