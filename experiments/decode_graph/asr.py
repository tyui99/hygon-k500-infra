"""Greedy ASR with a shared static decode graph; public FLEURS holdout only."""
import argparse
import json
import sys
import time
from pathlib import Path

import soundfile as sf
import torch
from transformers import AutoProcessor, Qwen3ASRForConditionalGeneration, StaticCache

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from fleurs_score import distance, units


def clips(processor):
    for lang in ("en", "zh"):
        manifest = Path(f"{lang}.lst").resolve(strict=True)
        rows = manifest.read_text().splitlines()
        if len(rows) != 8:
            raise ValueError("Expected eight pinned FLEURS clips per language")
        for i in (6, 7):
            key, reference, name, target = rows[i].split("|")
            if key != f"{lang}{i}" or name != key + ".wav" or reference != target:
                raise ValueError("Unexpected public sample")
            if Path(name).resolve(strict=True).parent != manifest.parent:
                raise ValueError("Audio and transcript manifest come from different directories")
            waveform, rate = sf.read(name, dtype="float32")
            if rate != 16000 or waveform.ndim != 1:
                raise ValueError("Expected mono 16 kHz audio")
            messages = [{"role": "user", "content": [{"type": "audio", "audio": waveform}]}]
            prompt = processor.apply_chat_template(
                messages, tokenize=True, return_dict=True, add_generation_prompt=True
            )
            data = {k: v.cuda() for k, v in prompt.items()
                    if k in ("input_ids", "input_features", "input_features_mask")}
            data["input_features"] = data["input_features"].bfloat16()
            if not prompt["attention_mask"].all():
                raise ValueError("Expected a single unpadded prompt")
            yield key, lang, units(reference, lang), data


@torch.inference_mode()
def main(root, limit):
    if limit < 2:
        raise ValueError("Need at least two generated tokens")
    torch.set_num_threads(3)
    processor = AutoProcessor.from_pretrained(root, local_files_only=True)
    net = Qwen3ASRForConditionalGeneration.from_pretrained(
        root, local_files_only=True, dtype=torch.bfloat16, attn_implementation="eager"
    ).cuda().eval()
    data = list(clips(processor))
    capacity = max(item[-1]["input_ids"].size(-1) for item in data) + limit
    cache = StaticCache(config=net.config.text_config, max_cache_len=capacity)
    pos = torch.arange(capacity, device="cuda")
    mask = torch.full((capacity, capacity), -torch.inf, dtype=torch.bfloat16, device="cuda").triu_(1)
    token = torch.empty((1, 1), dtype=torch.long, device="cuda")
    index = torch.empty_like(token)
    row = torch.empty((1, 1, 1, capacity), dtype=mask.dtype, device="cuda")
    stop = net.generation_config.eos_token_id or net.config.eos_token_id
    eos = set(stop if isinstance(stop, list) else [stop])

    def decode():
        out = net(token, position_ids=index, attention_mask={"full_attention": row},
                  past_key_values=cache, use_cache=True, logits_to_keep=1)
        return out.logits[:, -1].argmax(-1)

    def prefill(inputs):
        n = inputs["input_ids"].size(1)
        out = net(**inputs, past_key_values=cache, use_cache=True, logits_to_keep=1,
                  position_ids=pos[:n][None], attention_mask={"full_attention": mask[None, None, :n]})
        return out.logits[:, -1].argmax(-1)

    def run(inputs, use_graph):
        n = inputs["input_ids"].size(1)
        tokens = []
        torch.cuda.synchronize()
        start = time.perf_counter()
        cache.reset()
        token.copy_(prefill(inputs))
        value = token.item()
        first = time.perf_counter()
        tokens.append(value)
        while value not in eos and len(tokens) < limit:
            i = n + len(tokens) - 1
            index.copy_(pos[i : i + 1])
            row.copy_(mask[i : i + 1])
            if use_graph:
                graph.replay()
                token.copy_(static_next)
            else:
                token.copy_(decode())
            value = token.item()
            tokens.append(value)
        end = time.perf_counter()
        if int(cache.get_seq_length()) != n + len(tokens) - 1:
            raise RuntimeError("KV cache did not advance")
        if value not in eos:
            raise RuntimeError("No EOS before decode limit")
        return tokens, (first - start) * 1000, (end - start) * 1000

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        ref = {key: run(inputs, False)[0] for key, _, _, inputs in data}
        # An independent dynamic-cache reference also catches static prefill mistakes.
        for key, _, _, inputs in data:
            n = inputs["input_ids"].size(1)
            expected = net.generate(**inputs, attention_mask=torch.ones_like(inputs["input_ids"]),
                                    max_new_tokens=limit, do_sample=False, use_cache=True)
            native = expected[0, n:].tolist()
            if native != ref[key]:
                raise RuntimeError("Static eager differs from Transformers generate")
        sample = data[0][-1]
        cache.reset()
        token.copy_(prefill(sample))
        n = sample["input_ids"].size(1)
        index.copy_(pos[n : n + 1])
        row.copy_(mask[n : n + 1])
        # Capture one token only. Each request resets and refills the same KV storage.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            static_next = decode()
        for _, _, _, inputs in data:
            run(inputs, True)
        # ABBA, with the same clip ordering within each arm.
        for arm in [False, True, True, False]:
            for key, lang, gold, inputs in data:
                ids, first, total = run(inputs, arm)
                hypothesis = processor.decode(ids, return_format="transcription_only").strip()
                if not hypothesis:
                    raise RuntimeError("Empty transcript")
                print(json.dumps(dict(sample=key, arm="graph" if arm else "eager", tokens=len(ids),
                                      ttft_ms=first, total_ms=total, same=ids == ref[key],
                                      errors=distance(gold, units(hypothesis, lang)),
                                      reference_units=len(gold)), allow_nan=False), flush=True)
                if ids != ref[key]:
                    raise RuntimeError("Token sequence differs from the eager reference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--limit", type=int, default=128)
    args = parser.parse_args()
    main(args.model, args.limit)
