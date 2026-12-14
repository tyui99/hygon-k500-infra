"""Sequential warm requests for the public fixture. No user audio or raw responses."""
import hashlib
import http.client
import json
import statistics
import time
import wave


def measure(run, sample, transcribe, expected):
    with wave.open(str(sample), "rb") as audio:
        duration = audio.getnframes() / audio.getframerate()
    result = {
        "sample": sample.name,
        "sample_sha256": hashlib.sha256(sample.read_bytes()).hexdigest(),
        "audio_seconds": duration,
        "warmup_requests": 1,
        "concurrency": 1,
        "planned": 10,
        "requests": [],
    }
    out = run / "benchmark.json"
    for index in range(result["planned"]):
        start = time.perf_counter_ns()
        try:
            matched = transcribe() == expected
            status = "match" if matched else "mismatch"
        except (OSError, RuntimeError, ValueError, http.client.HTTPException) as exc:
            status = type(exc).__name__
        elapsed = (time.perf_counter_ns() - start) / 1_000_000
        row = {"request": index + 1, "elapsed_ms": round(elapsed, 3), "status": status}
        result["requests"].append(row)
        out.write_text(json.dumps(result, indent=2) + "\n")
        print(json.dumps(row), flush=True)
    times = [r["elapsed_ms"] for r in result["requests"] if r["status"] == "match"]
    result["failed"] = result["planned"] - len(times)
    if times:
        result["median_ms"] = round(statistics.median(times), 3)
        result["median_rtf"] = round(statistics.median(times) / (1000 * duration), 5)
    out.write_text(json.dumps(result, indent=2) + "\n")
    if result["failed"]:
        raise RuntimeError("Benchmark had failed requests. See private benchmark.json.")
