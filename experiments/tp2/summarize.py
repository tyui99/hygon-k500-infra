"""Check and aggregate paired benchmark JSONL without exporting transcript hashes."""
import argparse
import csv
import itertools
import json
from pathlib import Path

def expected_groups(levels):
    return {(task, concurrency): count
            for task, count in (("text", 16), ("zh", 8), ("en", 8))
            for concurrency in levels}


def read(path, expected):
    rows = {}
    for line in path.read_text().splitlines():
        record = json.loads(line)
        key = record["task"], record["concurrency"]
        if key in rows or record["requests"] != expected.get(key):
            raise ValueError("Unexpected or duplicated benchmark group")
        if len(record["hashes"]) != record["requests"]:
            raise ValueError("Incomplete sample identities")
        rows[key] = record
    if rows.keys() != expected.keys():
        raise ValueError("Incomplete benchmark")
    return rows


def write_csv(path, columns, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def summarize(runs, output, expected):
    metrics = []
    for label, groups in runs.items():
        for (task, concurrency), row in groups.items():
            metrics.append(dict(arm=label, task=task, concurrency=concurrency,
                                requests=row["requests"], wall_s=row["wall_s"],
                                requests_s=row["requests_s"],
                                latency_p50_s=row["latency_s"]["p50"],
                                latency_p95_s=row["latency_s"]["p95"],
                                ttft_p50_s=row.get("ttft_s", {}).get("p50"),
                                ttft_p95_s=row.get("ttft_s", {}).get("p95"),
                                tokens_s=row.get("tokens_s"), matched=row.get("matched"),
                                length_hits=row.get("length_hits"), errors=row.get("errors"),
                                reference_units=row.get("reference_units")))
    paired = []
    for (before, a), (after, b) in itertools.combinations(runs.items(), 2):
        for task, concurrency in expected:
            x, y = a[task, concurrency], b[task, concurrency]
            if (x["hashes"].keys() != y["hashes"].keys()
                    or x.get("reference_units") != y.get("reference_units")):
                raise ValueError("Unmatched observations")
            paired.append(dict(before=before, after=after, task=task,
                               concurrency=concurrency, pairs=x["requests"],
                               changed=sum(x["hashes"][key] != y["hashes"][key]
                                           for key in x["hashes"])))
    output.mkdir(parents=True, exist_ok=False)
    write_csv(output / "runs.csv", list(metrics[0]), metrics)
    if paired:
        write_csv(output / "paired.csv", list(paired[0]), paired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("runs", nargs="+", help="Unique labels followed by = and each JSONL path")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4])
    args = parser.parse_args()
    expected = expected_groups(args.concurrency)
    inputs = {}
    for item in args.runs:
        label, filename = item.split("=", 1)
        if not label or label in inputs:
            parser.error("Run labels must be nonempty and unique")
        inputs[label] = read(Path(filename), expected)
    summarize(inputs, args.output, expected)
