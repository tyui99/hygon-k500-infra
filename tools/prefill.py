"""Summarize one private, sequential benchmark without exporting log lines."""
import argparse
import hashlib
import json
import re
from pathlib import Path


def summarize(run):
    report = json.loads((run / "benchmark.json").read_text())
    raw = (run / "server.log").read_bytes()
    rows = re.findall(rb"#new-token: (\d+), #cached-token: (\d+)", raw)
    ok = raw.count(b'POST /v1/audio/transcriptions HTTP/1.1" 200')
    total = report["warmup_requests"] + report["planned"]
    if not (report["concurrency"] == 1 and report["failed"] == 0
            and report["warmup_requests"] == 1 and len(rows) == ok == total
            and len(report["requests"]) == report["planned"]
            and all(r["status"] == "match" for r in report["requests"])):
        raise ValueError("Incomplete or ambiguous run")
    return {
        "server_log_sha256": hashlib.sha256(raw).hexdigest(),
        "http_200": ok,
        "prefill": [{"new_tokens": int(n), "cached_tokens": int(c)} for n, c in rows],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    try:
        print(json.dumps(summarize(parser.parse_args().run), indent=2))
    except (OSError, KeyError, TypeError, ValueError):
        parser.exit(1, "Cannot associate each successful request with one prefill record. Inspect private logs.\n")
