"""One local service, one public audio fixture. Keep raw logs private."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import tempfile
import time

ROOT = Path(__file__).resolve().parents[1]
WORK = Path(os.environ["K100_WORK"])
PORT = int(os.environ.get("K100_PORT", "23695"))
HOST = "127.0.0.1"
SAMPLE = WORK / "src/omni/tests/data/query_to_cars.wav"
EXPECTED = "How many cars are there in the picture?"
HOOKS = ("schedule_batch.Req", "schedule_policy.PrefillAdder", "prefill_budget.PrefillBudget.check_prefill")


def request(path, data=None, headers=None):
    con = http.client.HTTPConnection(HOST, PORT, timeout=150 if data else 4)
    try:
        con.request("POST" if data else "GET", path, body=data, headers=headers or {})
        response = con.getresponse()
        if response.status != 200:
            raise RuntimeError(f"{path} returned HTTP {response.status}")
        return json.loads(response.read(65536))
    finally:
        con.close()


def transcribe():
    audio = SAMPLE.read_bytes()
    if hashlib.sha256(audio).hexdigest() != "b81f2f54222ff93c6a12000b2a98056543478af77b4d0772d78419f3095f7f7b":
        raise RuntimeError("Public audio checksum mismatch")
    boundary = "K100PublicAudioBoundary"
    fields = {"model": "qwen3-asr", "language": "en", "response_format": "json"}
    payload = "".join(
        f'--{boundary}\r\nContent-Disposition: form-data; name="{key}"\r\n\r\n{value}\r\n'
        for key, value in fields.items()
    )
    payload += (f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                'filename="query_to_cars.wav"\r\nContent-Type: audio/wav\r\n\r\n')
    data = payload.encode() + audio + f"\r\n--{boundary}--\r\n".encode()
    result = request("/v1/audio/transcriptions", data, {
        "Content-Type": "multipart/form-data; boundary=" + boundary})
    return result.get("text", "").strip()


def validate(log):
    if "Executed general plugin: hcu" not in log:
        raise RuntimeError("HCU registration did not complete")
    for hook in HOOKS:
        if not any("Applied " in line and hook + " (from: plugin=hcu" in line for line in log.splitlines()):
            raise RuntimeError("Missing HCU hook: " + hook)
    if not any(row["id"] == "qwen3-asr" for row in request("/v1/models")["data"]):
        raise RuntimeError("Model identity mismatch")
    if transcribe() != EXPECTED:
        raise RuntimeError("Unexpected transcript for the public fixture")
    print("HTTP 200 | " + EXPECTED, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if not (WORK / ".ready").is_file():
        raise SystemExit("Run setup first")
    with socket.socket() as sock:
        sock.bind((HOST, PORT))
    runs = WORK / "runs"
    runs.mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(dir=runs))
    log = run / "server.log"
    print("Private run directory:", run, flush=True)
    signal.signal(signal.SIGTERM, lambda *_: raise_stop())
    with log.open("wb") as output:
        proc = subprocess.Popen(["bash", str(ROOT / "scripts/runtime.sh")],
                                stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            deadline = time.monotonic() + 900
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError("Server exited before readiness. Inspect private server.log.")
                text = log.read_text(errors="replace")
                if "Application startup complete" in text and "Uvicorn running on" in text:
                    validate(text)
                    if args.benchmark:
                        from benchmark import measure
                        measure(run, SAMPLE, transcribe, EXPECTED)
                    break
                time.sleep(2)
            else:
                raise TimeoutError("Server startup exceeded 900s")
        finally:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            try:
                proc.terminate()
                proc.wait(timeout=35)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()
            except ProcessLookupError:
                proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"Unclean shutdown: {proc.returncode}")
    summary = {"sample": SAMPLE.name, "http": 200, "expected_text_matched": True,
               "plugin": "hcu", "applied": HOOKS, "exit": proc.returncode}
    (run / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")


def raise_stop():
    raise SystemExit(143)


if __name__ == "__main__":
    main()
