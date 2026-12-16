"""Run from a private directory containing the FLEURS subset and pinned vLLM client."""
import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
import time
from fleurs_score import distance, units

import aiohttp
import soundfile as sf
from scipy.signal import resample_poly
from benchmarks.dataset.seedtts import load_seedtts_samples

CLIENT = Path("endpoint_request_func.py").resolve()
if hashlib.sha256(CLIENT.read_bytes()).hexdigest() != "f3c482dcfa90297cc24b6667dfc8c4f8d43b6821d31f9ea61cc5095bf76f1fed":
    raise ValueError("expected vLLM v0.11.0 endpoint client")
sys.path.insert(0, str(CLIENT.parent))
import endpoint_request_func as client

os.environ.pop("OPENAI_API_KEY", None)


class Events(client.StreamedResponseHandler):
    """Use the final Omni transcription for vLLM's chat delta reader."""
    def add_chunk(self, chunk_bytes):
        result = []
        for line in super().add_chunk(chunk_bytes):
            if line.startswith("data: ") and line != "data: [DONE]":
                event = json.loads(line[6:])
                if "error" in event:
                    raise RuntimeError("SSE error")
                if "text" in event:
                    if event.get("finish_reason") == "length":
                        raise RuntimeError("truncated")
                    line = "data: " + json.dumps({"choices": [{"delta": {"content": event["text"]}}]})
            result.append(line)
        return [line.encode() for line in result]


client.StreamedResponseHandler = Events


async def main():
    data = {}
    for lang in ("zh", "en"):
        for sample in load_seedtts_samples(lang + ".lst"):
            x, sr = sf.read(sample.ref_audio, dtype="float32")
            if sr != 16000 or x.ndim != 1:
                raise ValueError("expected mono 16k")
            data[sample.sample_id] = (sample.ref_text, x, resample_poly(x, 3, 1))
    ids = [l+str(i) for i in range(8) for l in ("zh", "en")]
    url = "http://127.0.0.1:23878/v1/audio/transcriptions"
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=60)) as session:
        async def one(key, rate):
            lang = key[:2]
            ref = units(data[key][0], lang)
            x = data[key][1 if rate == 16000 else 2]
            req = client.RequestFuncInput("", url, 0, 256, "qwen3-asr",
                extra_body={"language": lang}, multi_modal_content={"audio": (x, rate)})
            t = time.perf_counter()
            out = await client.async_request_openai_audio(req, session)
            elapsed = time.perf_counter() - t
            hyp = units(out.generated_text, lang)
            if not out.success or not hyp:
                return dict(id=key, ms=round(elapsed*1000, 3), seconds=len(x)/rate,
                            failure="length" if "RuntimeError: truncated" in out.error else "invalid")
            return dict(id=key, ms=round(elapsed*1000, 3), seconds=len(x)/rate,
                        edits=distance(ref, hyp), n=len(ref), text=out.generated_text)

        for key in ids[:2]:
            for rate in (16000, 48000):
                result = await one(key, rate)
                if "failure" in result:
                    raise RuntimeError("warmup failed")
        print("warm OK", flush=True)
        for c in (1, 2, 4):
            sem = asyncio.Semaphore(c)

            async def limited(key):
                async with sem:
                    return await one(key, rate)

            for rate in (16000, 48000):
                start = time.perf_counter()
                rows = await asyncio.gather(*(limited(k) for k in ids))
                wall = time.perf_counter()-start
                print(json.dumps(dict(c=c, rate=rate, wall=wall, rows=rows)), flush=True)


if __name__ == "__main__":
    asyncio.run(main())
