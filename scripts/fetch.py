"""Acquire only pinned public artifacts. Never copy credentials or run downloaded code."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
STORE = Path(os.environ["K100_WORK"]) / "downloads"


def acquire(line):
    expected, name, url = line.split()
    dest = STORE / name
    if dest.is_absolute() and not dest.resolve().is_relative_to(STORE.resolve()):
        raise ValueError("Artifact outside download directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    source = dest if dest.is_file() else tmp
    if source == tmp:
        if "--cache-only-artifacts" in sys.argv:
            raise SystemExit("Missing offline artifact: " + name)
        subprocess.run(
            ["curl", "-q", "-fsSL", "--proto", "=https", "--proto-redir", "=https",
             "--connect-timeout", "20", "--max-time", "1800", "--retry", "3",
             "--output", str(tmp), url], check=True,
        )
    with source.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != expected:
        raise SystemExit(f"Checksum mismatch for {name}. Supply the exact pinned artifact.")
    if source == tmp:
        tmp.replace(dest)
    print("verified", name, flush=True)


if __name__ == "__main__":
    lines = (ROOT / "locks/artifacts.txt").read_text().splitlines()
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(acquire, lines))
