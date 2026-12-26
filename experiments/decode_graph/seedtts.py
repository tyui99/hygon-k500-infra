"""Drive the official ASR CLI. The working directory and all artifacts are private."""
import argparse
import json
import struct
import sys
from pathlib import Path

from benchmarks.__main__ import main


def snapshot(arm):
    rows = [struct.unpack("10Q", p.read_bytes()) for p in arm.glob("counts.*")]
    if not rows:
        raise RuntimeError("No worker counters")
    return [sum(values) for values in zip(*rows)]


def measure(args, lang, c, n, tag):
    src = args.en if lang == "en" else args.zh
    before = snapshot(args.arm)
    sys.argv = ['benchmarks', 'run', f'asr/seedtts-{lang}', '--base-url', args.url,
                '--model', 'Qwen/Qwen3-ASR-1.7B', '--concurrency', str(c), '--max-samples', str(n),
                '--repeats', '1', '--cache', 'warm', '--revision', '27f4c1adee83b5b29b7c4b375f6b976324bda308',
                '--dataset-source', str(src), '--output-dir', str(args.arm / tag)]
    try:
        main()
    except SystemExit as exc:
        if exc.code:
            raise
    delta = [a - b for a, b in zip(snapshot(args.arm), before, strict=True)]
    (args.arm / f"{tag}.json").write_text(json.dumps(delta))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", type=Path, help="Private worker overlay for one fresh server")
    parser.add_argument("--url", required=True)
    parser.add_argument("--en", type=Path, required=True)
    parser.add_argument("--zh", type=Path, required=True)
    parser.add_argument("--repeat-en32", action="store_true",
                        help="Only run two consecutive English C32 inventories after priming")
    args = parser.parse_args()
    measure(args, "en", 8, 12, "warm")
    if args.repeat_en32:
        measure(args, "en", 32, 512, "en32")
        measure(args, "en", 32, 512, "enrepeat")
        sys.exit(0)
    for concurrency, count in [(1, 32), (8, 128), (32, 512)]:
        for language in ("en", "zh"):
            measure(args, language, concurrency, count, f"{language}{concurrency}")
