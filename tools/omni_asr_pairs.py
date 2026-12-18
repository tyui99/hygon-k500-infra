"""Compare two single-language Omni ASR runs without printing sample contents."""

import argparse
import json
from collections import Counter
from math import isfinite
from pathlib import Path


def index(records):
    rows = {}
    for row in records:
        key = row["repeat"], row["id"]
        if key in rows:
            raise ValueError("duplicate repeat/id; select one concurrency per run")
        rows[key] = row
    return rows


def compare(before, after, before_sha256, after_sha256):
    """Use the same input fingerprint, normalizer and dataset for both arms."""
    if not before_sha256 or before_sha256 != after_sha256:
        raise ValueError("evaluation input mismatch")
    left, right = index(before), index(after)
    if not left or left.keys() != right.keys():
        raise ValueError("missing or unmatched observations")
    counts = Counter(total=len(left))
    for key, a in left.items():
        b = right[key]
        if not (a["is_success"] and b["is_success"]):
            counts["unscored"] += 1
            continue
        if not a["ref_norm"] or a["ref_norm"] != b["ref_norm"]:
            raise ValueError("reference mismatch")
        if not all(isfinite(r["wer"]) and r["wer"] >= 0 for r in (a, b)):
            raise ValueError("invalid error rate")
        if a["hyp_norm"] == b["hyp_norm"]:
            if a["wer"] != b["wer"]:
                raise ValueError("inconsistent scoring")
            counts["unchanged"] += 1
        elif b["wer"] < a["wer"]:
            counts["improved"] += 1
        elif b["wer"] > a["wer"]:
            counts["worsened"] += 1
        else:
            counts["changed_equal_error"] += 1
    return dict(counts)


def read_run(directory, concurrency):
    """Load one concurrency from Omni's schema-3 ASR artifacts."""
    summary = json.loads((directory / "results.json").read_text(encoding="utf-8"))
    if summary["schema_version"] != 3 or summary["partial"]:
        raise ValueError("requires a complete schema-3 result")
    loads = [item for item in summary["loads"] if item["concurrency"] == concurrency]
    if len(loads) != 1:
        raise ValueError("expected exactly one matching load")
    options = summary["options"]
    expected = loads[0]["repeats"]
    sizes = {item["repeat"]: item["requests"] for item in expected}
    if len(sizes) != len(expected) or len(sizes) != options["repeats"]:
        raise ValueError("incomplete or duplicated repeats")
    with (directory / "requests.jsonl").open(encoding="utf-8") as stream:
        rows = [row for row in map(json.loads, stream) if row["concurrency"] == concurrency]
    if Counter(row["repeat"] for row in rows) != sizes:
        raise ValueError("request counts disagree with results.json")
    fingerprint = summary["provenance"]["artifacts"]["evaluation_input_sha256"]
    settings = {key: options[key] for key in ("language", "temperature", "max_tokens")}
    settings["benchmark"] = summary["benchmark"]
    # Schema 3 gained optional controls without changing the input fingerprint.
    for key in (
        "asr", "stream", "cache", "warmup", "request_rate", "arrival_seed",
        "seed", "top_p", "top_k", "repetition_penalty",
    ):
        if key in options:
            settings[key] = options[key]
    return rows, fingerprint, settings


def compare_runs(before, after, concurrency):
    a, a_sha, settings_a = read_run(before, concurrency)
    b, b_sha, settings_b = read_run(after, concurrency)
    if settings_a != settings_b:
        raise ValueError("benchmark, decoding or load settings differ")
    return compare(a, b, a_sha, b_sha)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--concurrency", type=int, required=True)
    args = parser.parse_args()
    print(json.dumps(compare_runs(args.before, args.after, args.concurrency), sort_keys=True))
