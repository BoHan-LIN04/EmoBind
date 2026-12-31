"""Install the pinned numerical archive or replay the main table from this checkout."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parent
REPLAY = ROOT / "reproduction"
URL = "https://github.com/BoHan-LIN04/EmoBind/releases/download/v1.0.0/replication.zip"
ARCHIVE_SHA = "8a790a090e18e103d2d4a06549d707297338a9db3a348efd5913fd025fe87ad0"
SIZE = 134019079
DATA = {
    "openbook.json.gz",
    "findings.json.gz",
    "scores.npz",
    "states.npz",
    "results.json",
    "protocols.json",
    "reports.json.gz",
    "contrasts.json.gz",
    "corpora.json.gz",
    "quiz.json.gz",
}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def restore(path, folder=REPLAY):
    """Verify all members before copying only the ten data files. Never install code."""
    if path.stat().st_size != SIZE or digest(path) != ARCHIVE_SHA:
        raise ValueError("archive size or SHA-256 mismatch")
    manifest = (folder / "release_manifest.json").read_bytes()
    expected = json.loads(manifest)["files"]
    with zipfile.ZipFile(path) as z:
        if (
            set(z.namelist()) != set(expected) | {"release_manifest.json"}
            or len(z.namelist()) != len(expected) + 1
        ):
            raise ValueError("unexpected archive contents")
        if z.read("release_manifest.json") != manifest:
            raise ValueError("the archive and this checkout have different manifests")
        with tempfile.TemporaryDirectory(dir=folder, prefix=".incoming-") as staging:
            new = []
            for name, checksum in expected.items():
                if name != Path(name).name or "/" in name or "\\" in name:
                    raise ValueError("unexpected member name")
                dest = folder / name
                if dest.is_symlink():
                    raise ValueError("refusing symlink: " + name)
                if dest.exists():
                    if not dest.is_file() or digest(dest) != checksum:
                        raise ValueError("local file differs, refusing to overwrite: " + name)
                    continue
                if name not in DATA:
                    raise ValueError("missing source or log: " + name)
                stage = Path(staging) / name
                with z.open(name) as src, stage.open("xb") as f:
                    shutil.copyfileobj(src, f)
                if digest(stage) != checksum:
                    raise ValueError("member checksum mismatch: " + name)
                new.append((stage, dest))
            for stage, dest in new:
                # Never overwrite a file another invocation might have produced.
                os.link(stage, dest)
    print(f"Verified the release. Installed {len(new)} data files.", flush=True)


def download():
    with tempfile.TemporaryDirectory() as scratch:
        path = Path(scratch) / "replication.zip"
        request = urllib.request.Request(
            URL, headers={"User-Agent": "EmoBind-reproduction/1.0"}
        )
        print("Downloading the pinned replication archive (128 MiB).", flush=True)
        with urllib.request.urlopen(request, timeout=120) as remote, path.open("xb") as f:
            if not remote.geturl().startswith("https://"):
                raise ValueError("insecure download URL")
            while True:
                part = remote.read(1024 * 1024)
                if not part:
                    break
                if f.tell() + len(part) > SIZE:
                    raise ValueError("oversized response")
                f.write(part)
        restore(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--download", action="store_true", help="fetch the v1.0.0 archive via HTTPS"
    )
    source.add_argument("--archive", type=Path, help="use a local, original replication.zip")
    parser.add_argument("--full", action="store_true", help="execute all 13 numerical modules")
    parser.add_argument(
        "--only", nargs="+", help="execute named replay modules such as findings or reports"
    )
    parser.add_argument(
        "--hash-only", action="store_true", help="check release hashes without numerical replay"
    )
    parser.add_argument(
        "--exact-logs",
        action="store_true",
        help="require byte-equivalent printed logs on the reference stack",
    )
    parser.add_argument("--jobs", type=int, default=1, choices=range(1, 5))
    a = parser.parse_args()
    if a.full and a.only:
        parser.error("choose either --full or --only")
    if a.download:
        download()
    if a.archive:
        restore(a.archive.resolve())
    if not any((a.full, a.only, a.hash_only, a.archive, a.download, a.exact_logs)):
        from examples.main_table import main as table

        table()
        return
    if any(not (REPLAY / name).is_file() for name in DATA):
        parser.error("use --download or --archive PATH once before running full replay")
    args = [sys.executable, "-B", "verify_release.py", "--jobs", str(a.jobs)]
    if a.only:
        args += ["--only", *a.only]
    if a.hash_only or not (a.full or a.only or a.exact_logs):
        args.append("--hash-only")
    if a.exact_logs:
        args.append("--exact-logs")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    for key in ("PYTHONOPTIMIZE", "PYTHONPATH", "PYTHONHOME"):
        env.pop(key, None)
    return subprocess.call(args, cwd=REPLAY, env=env)


if __name__ == "__main__":
    sys.exit(main())
