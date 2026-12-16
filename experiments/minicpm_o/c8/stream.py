"""Local C8 streaming diagnostic. Emit only timing, counts and correctness."""
import asyncio
import json
import math
import time

import aiohttp

clock = time.perf_counter
url = "http://127.0.0.1:23879/v1/chat/completions"


async def request(session, i):
    target = " ".join(str(x) for x in range(i, i + 8))
    prompt = "Repeat exactly these numbers, separated with spaces. No other text: "
    payload = dict(model="minicpm-o", messages=[dict(role="user", content=prompt + target)],
                   temperature=0, max_tokens=32, stream=True)
    start = clock()
    chunks = []
    finish = None
    async with session.post(url, json=payload, allow_redirects=False) as response:
        response.raise_for_status()
        async for line in response.content:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            choices = json.loads(data)["choices"]
            if not choices:
                continue
            item = choices[0]
            text = item["delta"].get("content")
            if text:
                chunks.append(text)
            finish = item.get("finish_reason") or finish
    if not chunks or not finish:
        raise ValueError("incomplete stream")
    return 1000 * (clock() - start), "".join(chunks).strip() == target, finish == "length"


async def main():
    slots = asyncio.Semaphore(8)
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90)) as session:
        async def one(i):
            async with slots:
                return await request(session, i % 16 + 1)

        await asyncio.gather(*(one(i) for i in range(8)))
        measured = []
        wall = 0
        for _ in range(3):
            start = clock()
            rows = await asyncio.gather(*(one(i) for i in range(32)))
            elapsed = clock() - start
            wall += elapsed
            measured.extend(rows)
            print(f"round_rps={len(rows) / elapsed:.3f}")
        rank = math.ceil(0.95 * len(measured)) - 1
        p95 = sorted(row[0] for row in measured)[rank]
        matches = sum(row[1] for row in measured)
        truncated = sum(row[2] for row in measured)
        print(f"rps={len(measured) / wall:.3f} p95_ms={p95:.1f} "
              f"matches={matches}/96 truncated={truncated}")
        if matches != 96 or truncated:
            raise SystemExit("quality gate failed")


if __name__ == "__main__":
    asyncio.run(main())
