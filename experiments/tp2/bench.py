"""Private client for paired MiniCPM-o text and ASR measurements."""
import argparse
import asyncio
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import aiohttp

from fleurs_score import distance, units

MODEL = "minicpm-o"


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def distribution(values):
    if not values:
        return {}
    return dict(p50=statistics.median(values),
                p95=sorted(values)[math.ceil(0.95 * len(values)) - 1])


async def text_request(session, base, index):
    target = " ".join(map(str, range(index, index + 16)))
    prompt = "Repeat exactly these numbers, separated with spaces. No other text: " + target
    payload = dict(model=MODEL, messages=[dict(role="user", content=prompt)],
                   temperature=0, max_tokens=96, stream=True,
                   stream_options=dict(include_usage=True))
    started = time.perf_counter()
    parts = []
    first = None
    tokens = None
    finish = None
    async with session.post(base + "/chat/completions", json=payload) as response:
        if response.status != 200:
            raise RuntimeError(f"chat HTTP {response.status}")
        async for line in response.content:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            event = json.loads(data)
            if event.get("error"):
                raise RuntimeError("stream returned an error")
            if event.get("usage"):
                tokens = event["usage"].get("completion_tokens")
            for choice in event.get("choices", []):
                value = choice.get("delta", {}).get("content")
                if value:
                    if first is None:
                        first = time.perf_counter() - started
                    parts.append(value)
                if choice.get("finish_reason") is not None:
                    finish = choice["finish_reason"]
    text = "".join(parts).strip()
    if first is None or finish is None:
        raise RuntimeError("incomplete chat stream")
    return dict(id=str(index), latency_s=time.perf_counter() - started, ttft_s=first,
                tokens=tokens, matched=text == target, finish=finish, hash=digest(text))


async def asr_request(session, base, item):
    language, index, row = item
    key, reference, wav, _ = row.split("|")
    if key != f"{language}{index}" or wav != key + ".wav" or Path(wav).is_symlink():
        raise ValueError("expected local public FLEURS inputs")
    form = aiohttp.FormData()
    for field, value in dict(model=MODEL, language=language,
                             response_format="json", temperature="0").items():
        form.add_field(field, value)
    form.add_field("file", Path(wav).read_bytes(), filename=wav, content_type="audio/wav")
    started = time.perf_counter()
    async with session.post(base + "/audio/transcriptions", data=form) as response:
        if response.status != 200:
            raise RuntimeError(f"ASR HTTP {response.status}")
        result = await response.json()
    hyp, gold = units(result["text"], language), units(reference, language)
    return dict(id=key, latency_s=time.perf_counter() - started,
                errors=distance(gold, hyp), reference_units=len(gold),
                hash=digest(json.dumps(hyp, ensure_ascii=False)))


async def measure(session, bases, name, request, inputs, concurrency):
    slots = asyncio.Semaphore(concurrency)

    async def one(index, item):
        async with slots:
            return await request(session, bases[index % len(bases)], item)

    started = time.perf_counter()
    rows = await asyncio.gather(*(one(index, item) for index, item in enumerate(inputs)))
    elapsed = time.perf_counter() - started
    result = dict(task=name, concurrency=concurrency, requests=len(rows),
                  wall_s=elapsed, requests_s=len(rows) / elapsed,
                  latency_s=distribution([r["latency_s"] for r in rows]))
    if name == "text":
        result.update(ttft_s=distribution([r["ttft_s"] for r in rows]),
                      matched=sum(r["matched"] for r in rows),
                      length_hits=sum(r["finish"] == "length" for r in rows))
        if all(r["tokens"] is not None for r in rows):
            result["tokens_s"] = sum(r["tokens"] for r in rows) / elapsed
    else:
        result.update(errors=sum(r["errors"] for r in rows),
                      reference_units=sum(r["reference_units"] for r in rows))
    result["hashes"] = {r["id"]: r["hash"] for r in rows}
    print(json.dumps(result), flush=True)


async def main(args):
    bases = [url.rstrip("/") + "/v1" for url in (args.url or ["http://127.0.0.1:23879"])]
    if len(bases) not in (1, 2) or len(set(bases)) != len(bases):
        raise ValueError("Expected one endpoint or two distinct replicas")
    if not args.concurrency or any(value < 1 for value in args.concurrency) or len(set(args.concurrency)) != len(args.concurrency):
        raise ValueError("Expected distinct positive concurrency levels")
    inputs = {}
    for lang in ("zh", "en"):
        values = Path(lang + ".lst").read_text().splitlines()
        if len(values) != 8:
            raise ValueError("expected 8 public FLEURS clips per language")
        inputs[lang] = [(lang, i, row) for i, row in enumerate(values)]
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=120)) as session:
        for base in bases:
            await text_request(session, base, 97)
            for lang in inputs:
                await asr_request(session, base, inputs[lang][0])
        for concurrency in args.concurrency:
            await measure(session, bases, "text", text_request, range(1, 17), concurrency)
            for lang, values in inputs.items():
                await measure(session, bases, lang, asr_request, values, concurrency)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", action="append", help="Repeat for two independent replicas")
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4])
    asyncio.run(main(parser.parse_args()))
