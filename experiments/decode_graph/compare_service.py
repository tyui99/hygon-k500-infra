"""Print only public, paired aggregates of two private Omni benchmark directories."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from omni_asr_pairs import compare_runs


def summarize(arm, tag, concurrency, count):
    doc = json.loads((arm / tag / "results.json").read_text())
    load, = doc["loads"]
    run, = load["repeats"]
    if (load["concurrency"] != concurrency or run["requests"] != count
            or run["scored"] != count or run["failed"] or run["rejected"] or run["skipped"]
            or run["max_token_hits"]):
        raise ValueError("Incomplete or censored arm")
    counters = json.loads((arm / f"{tag}.json").read_text())
    steps, calls = sum(counters[1:5]), sum(counters[6:10])
    if steps <= 0:
        raise ValueError("Missing decode observations")
    latency = run["speed"]["latency_s"]
    return {
        "unique": doc["inputs"]["unique"],
        "error": run["accuracy"]["wer" if tag.startswith("en") else "cer"],
        "rps": run["speed"]["throughput_rps"],
        "p50": latency["p50"],
        "p95": latency["p95"],
        "p99": latency["p99"],
        "decode_steps": steps,
        "replays": calls,
    }


def report(a, b, concurrency, count):
    for lang in ("en", "zh"):
        tag = f"{lang}{concurrency}"
        pair = compare_runs(a / tag, b / tag, concurrency)
        if pair.get("unscored", 0) or pair["total"] != count:
            raise ValueError("Missing paired scores")
        before = summarize(a, tag, concurrency, count)
        after = summarize(b, tag, concurrency, count)
        if before["replays"] or before["unique"] != after["unique"]:
            raise ValueError("Invalid control or unpaired corpus")
        if not after["replays"]:
            raise ValueError("No full Decode replay, inspect capture and admission")
        print(json.dumps({
            "lang": lang, "concurrency": concurrency, "off": before, "on": after,
            "pairs": pair,
        }, allow_nan=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("off", type=Path)
    parser.add_argument("on", type=Path)
    args = parser.parse_args()
    for concurrency, count in [(1, 32), (8, 128), (32, 512)]:
        report(args.off, args.on, concurrency, count)
