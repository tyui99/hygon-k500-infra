"""Select the private audio cases by position in the pinned English CLI workload."""
import argparse
import asyncio
import json
from pathlib import Path

import aiohttp

CASES = (279, 493)


def make_controls(arm, off, first, second, tokenizer_dir):
    from tokenizers import Regex, Tokenizer, models, pre_tokenizers

    vocab = str(tokenizer_dir / "vocab.json")
    merges = str(tokenizer_dir / "merges.txt")
    enc = Tokenizer(models.BPE.from_file(vocab, merges))
    split = Regex(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+")
    enc.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(split, behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    arms = []
    for src in (off, first, second):
        with (src / "raw_outputs.jsonl").open() as f:
            arms.append([json.loads(line) for line in f])
    controls = {}
    for i, contender, length in zip(CASES, (1, 2), (4, 14), strict=True):
        if len({run[i]["request_id"] for run in arms}) != 1:
            raise ValueError("Input order differs")
        a, b = (enc.encode(arms[k][i]["text"]).ids for k in (0, contender))
        if a[:length] != b[:length] or a[length] == b[length]:
            raise ValueError("Use the original paired cases or select new split positions")
        controls[i] = {"shared": a[:length]}
    with (arm.parent / "fixed.private").open("x") as f:
        json.dump(controls, f)


async def exercise(arm, folder, url, model, *, prefill=False):
    manifest = (folder / "meta.lst").read_text().splitlines()

    async def send(i):
        _, _, name, _ = manifest[i].split("|")
        path = (folder / name).resolve(strict=True)
        if path.parent != folder.resolve() or path.suffix != ".wav":
            raise ValueError("Expected an audio clip in the private corpus")
        form = aiohttp.FormData()
        for field, value in (("model", model), ("language", "en"), ("response_format", "json")):
            form.add_field(field, value)
        form.add_field("file", path.read_bytes(), filename="sample.wav", content_type="audio/wav")
        async with session.post(url + "/v1/audio/transcriptions", data=form) as response:
            response.raise_for_status()
            if not (await response.json()).get("text"):
                raise RuntimeError("Unscored transcription")

    a, b = CASES
    windows = [list(range(256, 288)), list(range(480, 512))]
    panels = {
        "one": [[a], [b]],
        "two": [[a, b], [b, a]],
        "four": [[a, b, a, b], [b, a, b, a]],
        "triples": [[b, a, b], [a, b, a]],
        "many": windows,
        "reverse": [batch[::-1] for batch in windows],
        "roll": [[a, b, b, a], [b, b, a, a]],
    }
    if prefill:
        panels = {"setup": [[a]], "E": [[a], [b]], "GE": [[a], [b], [a], [b]]}
    marker = arm / "armed"
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=150)) as session:
        for name, batches in panels.items():
            for rep, batch in enumerate(batches):
                with marker.open("x") as f:
                    if prefill:
                        f.write("setup" if name == "setup" else f"{name}{rep % 2}")
                    else:
                        json.dump({"arm": f"{name}{rep}"}, f)
                try:
                    await asyncio.gather(*(send(i) for i in batch))
                finally:
                    marker.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", type=Path)
    sub = parser.add_subparsers(dest="mode", required=True)
    prep = sub.add_parser("select")
    prep.add_argument("checkpoint", type=Path)
    prep.add_argument("runs", nargs=3, type=Path, metavar="RUN")
    play = sub.add_parser("send")
    play.add_argument("english", type=Path)
    play.add_argument("--url", required=True)
    play.add_argument("--model", default="Qwen/Qwen3-ASR-1.7B")
    play.add_argument("--prefill", action="store_true", help="Serialized neighbor controls")
    opts = parser.parse_args()
    if opts.mode == "select":
        make_controls(opts.arm, *opts.runs, opts.checkpoint)
    else:
        asyncio.run(exercise(opts.arm, opts.english, opts.url, opts.model, prefill=opts.prefill))
