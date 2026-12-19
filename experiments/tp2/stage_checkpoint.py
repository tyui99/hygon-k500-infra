"""Stage a public MiniCPM-o checkpoint's root files for text-only serving."""
import argparse
import hashlib
import json
import re
import shutil
import time
from pathlib import Path


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify(source, target, files):
    for file in files:
        staged = target / file.name
        if not staged.is_file() or staged.stat().st_size != file.stat().st_size:
            raise RuntimeError(f"Missing or truncated file: {file.name}")
        metadata = source / ".cache/huggingface/download" / (file.name + ".metadata")
        if file.suffix == ".safetensors" and metadata.is_file():
            lines = metadata.read_text().splitlines()
            etag = lines[1] if len(lines) > 1 else ""
        else:
            etag = ""
        expected = etag if re.fullmatch("[0-9a-f]{64}", etag) else sha256(file)
        if sha256(staged) != expected:
            raise RuntimeError(f"Checkpoint checksum mismatch: {file.name}")
    if (source / "assets").exists() and (target / "assets").resolve() != (source / "assets").resolve():
        raise RuntimeError("Expected the original public assets directory")
    print(f"Verified {len(files)} root files by size and SHA-256", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("target", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    source, target = args.source.resolve(), args.target.resolve()
    if source == target or source in target.parents:
        raise ValueError("Use an independent staging directory")
    if json.loads((source / "config.json").read_text()).get("model_type") != "minicpmo":
        raise ValueError("Expected a MiniCPM-o checkpoint")
    files = [file for file in sorted(source.iterdir())
             if file.is_file() and not file.name.startswith(".")]
    if not args.verify_only:
        needed = sum(file.stat().st_size for file in files)
        if shutil.disk_usage(target.parent).free < needed:
            raise RuntimeError("Insufficient staging space")
        target.mkdir(mode=0o700, exist_ok=False)
        start = time.perf_counter()
        for file in files:
            shutil.copy2(file, target / file.name)
        if (source / "assets").exists():
            (target / "assets").symlink_to(source / "assets", target_is_directory=True)
        print(f"Copy seconds: {time.perf_counter() - start:.2f}", flush=True)
    verify(source, target, files)
