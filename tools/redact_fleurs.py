"""Read a private client log and emit only fixed IDs, measurements and output digests."""
import hashlib
import json
import math
import sys

from fleurs_score import units


def positive(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
        raise ValueError("invalid measurement")
    return value


def sanitize(stream):
    if next(stream).strip() != "warm OK":
        raise ValueError("missing warmup")
    clean = []
    for c in (1, 2, 4):
        for rate in (16000, 48000):
            cell = json.loads(next(stream))
            if (cell["c"], cell["rate"]) != (c, rate) or len(cell["rows"]) != 16:
                raise ValueError("unexpected matrix")
            rows = []
            for i, raw in enumerate(cell["rows"]):
                key = ("zh", "en")[i % 2] + str(i // 2)
                if raw["id"] != key:
                    raise ValueError("unexpected sample")
                row = dict(id=key, ms=positive(raw["ms"]), seconds=positive(raw["seconds"]))
                if "failure" in raw:
                    if raw["failure"] not in ("length", "invalid"):
                        raise ValueError("unsupported failure")
                    row["failure"] = raw["failure"]
                else:
                    if type(raw["edits"]) is not int or raw["edits"] < 0 or not raw["text"].strip():
                        raise ValueError("invalid score")
                    norm = json.dumps(units(raw["text"], key[:2]), ensure_ascii=True)
                    row.update(normalized_sha256=hashlib.sha256(norm.encode()).hexdigest(),
                               n=positive(raw["n"]), edits=raw["edits"],
                               output_sha256=hashlib.sha256(raw["text"].encode()).hexdigest())
                rows.append(row)
            clean.append(dict(c=c, rate=rate, wall=positive(cell["wall"]), rows=rows))
    if stream.read().strip():
        raise ValueError("trailing data")
    return clean


if __name__ == "__main__":
    print(json.dumps(sanitize(sys.stdin)))
