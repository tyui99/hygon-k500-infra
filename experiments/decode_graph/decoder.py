"""Replay the text decoder only, on local Qwen3-compatible checkpoints."""
import argparse
import json
import time
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import Qwen3Config, Qwen3ForCausalLM, StaticCache


def load_text(root):
    config = json.loads((root / "config.json").read_text())
    if config["model_type"] == "qwen3_asr":
        text, prefix = config["thinker_config"]["text_config"], "thinker."
    elif config["model_type"] == "minicpmo":
        text, prefix = config, "llm."
    else:
        raise ValueError("Expected Qwen3-ASR or MiniCPM-o")
    # A text-only compatibility harness: exclude the original multimodal frontend.
    cfg = Qwen3Config(**text)
    cfg._attn_implementation = "eager"
    with torch.device("meta"):
        net = Qwen3ForCausalLM(cfg)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    tensors = {}
    for shard in sorted(set(index.values())):
        if Path(shard).name != shard or not shard.endswith(".safetensors"):
            raise ValueError("Expected a local safetensors shard name")
        with safe_open(root / shard, framework="pt", device="cpu") as reader:
            for name in reader.keys():
                if name.startswith((prefix + "model.", prefix + "lm_head.")):
                    tensors[name[len(prefix):]] = reader.get_tensor(name).to(torch.bfloat16)
    if cfg.tie_word_embeddings:
        embed = tensors["model.embed_tokens.weight"]
        if "lm_head.weight" in tensors and not torch.equal(embed, tensors["lm_head.weight"]):
            raise ValueError("Checkpoint has a distinct head")
        tensors["lm_head.weight"] = embed
    net.load_state_dict(tensors, strict=True, assign=True)
    net.model.rotary_emb = type(net.model.rotary_emb)(config=cfg)
    return net.eval().requires_grad_(False).to(device="cuda", dtype=torch.bfloat16)


@torch.inference_mode()
def main(root, batch, length, steps):
    torch.set_num_threads(3)
    net = load_text(root)
    g = torch.Generator().manual_seed(6101)
    ids = torch.randint(100, 8192, (batch, length + steps), generator=g).cuda()
    positions = torch.arange(length + steps, device="cuda")
    mask = torch.full((length + steps, length + steps), -torch.inf, device="cuda",
                      dtype=torch.bfloat16).triu_(1)
    cache = StaticCache(config=net.config, max_cache_len=length + steps)
    token = torch.empty((batch, 1), dtype=torch.long, device="cuda")
    position = torch.empty((1, 1), dtype=torch.long, device="cuda")
    attn = torch.empty((1, 1, 1, length + steps), dtype=torch.bfloat16, device="cuda")

    def prefill():
        cache.reset()
        net(ids[:, :length], past_key_values=cache, use_cache=True, logits_to_keep=1,
            position_ids=positions[:length][None], attention_mask={"full_attention": mask[None, None, :length]})

    def stage(i):
        token.copy_(ids[:, i:i + 1])
        position.copy_(positions[i:i + 1])
        attn.copy_(mask[i:i + 1])

    def decode():
        return net(token, position_ids=position, attention_mask={"full_attention": attn},
                   past_key_values=cache, use_cache=True, logits_to_keep=1).logits

    def replay(use_graph):
        prefill()
        logits = []
        torch.cuda.synchronize()
        start = time.perf_counter()
        for i in range(length, length + steps):
            stage(i)
            if use_graph:
                graph.replay()
                value = static_logits
            else:
                value = decode()
            logits.append(value.clone())
        torch.cuda.synchronize()
        elapsed = (time.perf_counter() - start) * 1000 / steps
        if int(cache.get_seq_length()) != length + steps:
            raise RuntimeError("KV length did not advance")
        return torch.cat(logits, dim=1).float(), elapsed

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        ref, _ = replay(False)
        prefill()
        stage(length)
        graph = torch.cuda.CUDAGraph()
        start = time.perf_counter()
        with torch.cuda.graph(graph, stream=stream):
            static_logits = decode()
        torch.cuda.synchronize()
        print(json.dumps(dict(capture_ms=(time.perf_counter() - start) * 1000, batch=batch, length=length,
                              layers=len(net.model.layers))), flush=True)
        replay(True)
        for arm in [False, True, True, False, True, False, False, True]:
            val, ms = replay(arm)
            diff = val - ref
            metrics = dict(arm="graph" if arm else "eager", step_ms=ms,
                           top1_changed=int((val.argmax(-1) != ref.argmax(-1)).sum()),
                           positions=steps * batch, max_abs=float(diff.abs().max()),
                           relative_l2=float(diff.norm() / ref.norm()))
            print(json.dumps(metrics, allow_nan=False), flush=True)
            if metrics["max_abs"] != 0:
                raise RuntimeError("Decode logits differ from the eager reference")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--length", type=int, default=64)
    parser.add_argument("--steps", type=int, default=16)
    args = parser.parse_args()
    if min(args.batch, args.length, args.steps) < 1:
        parser.error("batch, length and steps must be positive")
    main(args.model, args.batch, args.length, args.steps)
