"""Compare two single-language Omni ASR runs without printing sample contents."""

from collections import Counter
from math import isfinite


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
