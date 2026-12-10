"""Install the pinned MobileSAM checkpoint for online perception."""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen


VENDOR = Path(__file__).resolve().parents[1] / "workcell/cpu_vendor/MobileSAM"


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def prepare(local_source=None):
    manifest = json.loads((VENDOR / "MANIFEST.json").read_text())
    spec = next(entry for entry in manifest["files"] if entry["path"] == "weights/mobile_sam.pt")
    dest = VENDOR / spec["path"]
    if dest.is_file() and sha256(dest) == spec["sha256"]:
        return dest
    url = f"https://raw.githubusercontent.com/{manifest['repo']}/{manifest['commit']}/{spec['path']}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        temp = Path(staging) / dest.name
        source = Path(local_source).expanduser().open("rb") if local_source else urlopen(url, timeout=90)
        with closing(source), temp.open("wb") as out:
            shutil.copyfileobj(source, out)
        if temp.stat().st_size != spec["bytes"] or sha256(temp) != spec["sha256"]:
            raise ValueError("MobileSAM checkpoint failed size or SHA-256 validation")
        temp.replace(dest)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-file", default=os.environ.get("MOBILE_SAM_CHECKPOINT"))
    print(prepare(parser.parse_args().from_file))
