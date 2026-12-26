"""Single-card optimizer comparison on the public MiniCPM-o Whisper backbone."""
import argparse
import json
import sys
import time
from pathlib import Path

import soundfile as sf
import torch
from safetensors import safe_open
from torch import nn
from transformers import WhisperConfig, WhisperFeatureExtractor
from transformers.models.whisper.modeling_whisper import WhisperEncoder

from matched import MatchedAdamW


def backbone(root):
    config = WhisperConfig(**json.loads((root / "config.json").read_text())["audio_config"])
    config._attn_implementation = "sdpa"
    encoder = WhisperEncoder(config)
    index = json.loads((root / "model.safetensors.index.json").read_text())["weight_map"]
    state = {}
    for shard in sorted({s for k, s in index.items() if k.startswith("apm.")}):
        with safe_open(root / shard, framework="pt") as weights:
            for key in weights.keys():
                if key.startswith("apm."):
                    state[key[4:]] = weights.get_tensor(key)
    encoder.load_state_dict(state, strict=True)
    return nn.ModuleDict(dict(encoder=encoder, head=nn.Linear(config.d_model, 2)))


def features():
    extractor = WhisperFeatureExtractor(feature_size=80)
    waves = []
    for lang in ("en", "zh"):
        manifest = Path(f"{lang}.lst").resolve(strict=True)
        rows = manifest.read_text().splitlines()
        if len(rows) != 8:
            raise ValueError("Expected 8 pinned clips per language")
        for i, row in enumerate(rows):
            name, ref, audio, target = row.split("|")
            if (name != f"{lang}{i}" or ref != target or audio != name + ".wav"
                    or Path(audio).resolve(strict=True).parent != manifest.parent):
                raise ValueError("FLEURS pairing mismatch")
            wave, rate = sf.read(audio, dtype="float32")
            if rate != 16000 or wave.ndim != 1 or not 0 < wave.size <= 480000:
                raise ValueError("Expected 16 kHz mono clips up to 30 seconds")
            waves.append(wave)
    data = extractor(waves, sampling_rate=16000, return_tensors="pt", return_attention_mask=True)
    lengths = (data.attention_mask.sum(-1) + 1) // 2
    mask = torch.arange(1500)[None, :] < lengths[:, None]
    labels = torch.arange(16) // 8
    return data.input_features.cuda(), mask.cuda(), labels.cuda()


def loss(net, pool, ids):
    x, mask, labels = (item[ids] for item in pool)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        h = net.encoder(x).last_hidden_state
        pooled = (h.float() * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        return nn.functional.cross_entropy(net.head(pooled), labels)


def run(net, pool, mode, steps):
    params = [p for p in net.parameters() if p.requires_grad]
    if mode == "matched":
        opt = MatchedAdamW(params, lr=1e-5)
    else:
        opt = torch.optim.AdamW(params, lr=1e-5, foreach=True, fused=False)
    order = torch.tensor([[i % 6, 8 + (5 * i + 1) % 6] for i in range(steps)], device="cuda")
    times = [[torch.cuda.Event(enable_timing=True) for _ in range(3)] for _ in order]
    losses = []
    torch.cuda.reset_peak_memory_stats()
    for i, (start, grad, end) in enumerate(times):
        if i == 8:
            torch.cuda.synchronize()
            t0 = time.monotonic()
        start.record()
        opt.zero_grad(set_to_none=True)
        value = loss(net, pool, order[i])
        value.backward()
        grad.record()
        opt.step()
        end.record()
        losses.append(value.detach())
    torch.cuda.synchronize()
    elapsed = time.monotonic() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30
    with torch.no_grad():
        val = loss(net.eval(), pool, torch.tensor([6, 7, 14, 15], device="cuda"))
    if mode == "matched":
        moments = opt.first + opt.second
    else:
        moments = [opt.state[p][key] for key in ("exp_avg", "exp_avg_sq") for p in params]
    rows = [dict(step=i + 1, loss=v, update_ms=g.elapsed_time(e), total_ms=s.elapsed_time(e))
            for i, ((s, g, e), v) in enumerate(zip(times, torch.stack(losses).tolist()))]
    stats = dict(mode=mode, steps=steps, holdout=val.item(), peak_gib=peak,
                 wall_ms=elapsed * 1000 / (steps - 8), rows=rows)
    return stats, [[p.detach().cpu() for p in group] for group in [params, moments]]


def energy(a, b):
    return sum((x - y).square().sum(dtype=torch.float64).item()
               for x, y in zip(a, b, strict=True))


def main(root, steps, *, control=False):
    if steps < 16:
        raise ValueError("Need at least 16 steps")
    pool = features()
    torch.manual_seed(6101)
    net = backbone(root)
    initial = {k: v.clone() for k, v in net.state_dict().items()}
    orig = [p.detach().clone() for p in net.parameters() if p.requires_grad]
    net.cuda()
    reference = None
    base = None
    order = ("foreach", "foreach", "matched") if control else ("foreach", "matched", "matched", "foreach")
    for mode in order:
        net.zero_grad(set_to_none=True)
        net.load_state_dict(initial)
        torch.manual_seed(6101)
        result, state = run(net.train(), pool, mode, steps)
        if reference is None:
            reference = state
            base = result
        for key, candidate, expected in zip(("params", "moments"), state, reference):
            result[key + "_max_abs"] = max((a - b).abs().max().item()
                                          for a, b in zip(candidate, expected, strict=True))
        result["loss_max_abs"] = max(abs(a["loss"] - b["loss"])
                                     for a, b in zip(result["rows"], base["rows"], strict=True))

        denom = energy(reference[0], orig)
        if not denom > 0:
            raise RuntimeError("Missing reference update")
        result["update_rel_l2"] = (energy(state[0], reference[0]) / denom) ** 0.5
        result["loss_rel"] = max(abs(a["loss"] / b["loss"] - 1)
                                 for a, b in zip(result["rows"], base["rows"], strict=True))
        result["val_rel"] = abs(result["holdout"] / base["holdout"] - 1)
        print(json.dumps(result, allow_nan=False), flush=True)
        drift = max(result["update_rel_l2"], result["loss_rel"], result["val_rel"])
        if control and drift > 1e-3:
            print("Outside paired tolerance, diagnostic only", file=sys.stderr)
        if not control and drift > 1e-3:
            raise RuntimeError("Divergence: stop before reporting a speedup")
        del state


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--steps", type=int, default=64)
    parser.add_argument("--native-repeat", action="store_true",
                        help="Run two native arms and one matched arm for diagnosis only")
    parser.add_argument("--deterministic", action="store_true",
                        help="Request deterministic algorithms for the paired control")
    args = parser.parse_args()
    if args.deterministic and not args.native_repeat:
        parser.error("--deterministic requires --native-repeat")
    if args.deterministic:
        with torch.backends.cudnn.flags(deterministic=True, benchmark=False):
            torch.use_deterministic_algorithms(True)
            main(args.checkpoint, args.steps, control=True)
    else:
        main(args.checkpoint, args.steps, control=args.native_repeat)
