"""Offline-only Qwen3-ASR probe for a private, single-request TP1 worker."""

import copy
import json
import os
from pathlib import Path

import torch
from sglang.srt.model_executor.model_runner import ModelRunner

root = Path(os.environ["K100_TRACE_LAYER"])
armed = root / "armed"
original = ModelRunner.forward
reference = {}


def log(**fields):
    with (root / "prefill.jsonl").open("a") as stream:
        print(json.dumps(fields, allow_nan=False), file=stream)


def delta(x, y):
    if x.shape != y.shape or x.dtype != y.dtype:
        raise ValueError("Mismatched operands")
    return [(x != y).sum().item(), (x.float() - y.float()).abs().max().item()]


def compare(rows, n, single):
    a, b, b2, a2 = [x[:n] for x in rows]
    return dict(neighbor=delta(a, b), aa=delta(a, a2), bb=delta(b, b2), single=delta(single, a))


def install_audio_probe(model):
    encode = model.get_audio_feature

    def audio(items):
        hidden = encode(items)
        if not armed.exists() or len(items) != 1:
            return hidden
        item = items[0]
        target = hidden.detach().clone().flatten(0, -2)
        n = len(target)
        for size in (2, 3, 4):
            rows = []
            for shift in (7, -11, -11, 7):
                group = [copy.copy(item) for _ in range(size)]
                for i in range(1, size):
                    group[i].feature = item.feature.roll(shift * i, -1)
                z = encode(group).reshape(-1, target.shape[-1])
                if len(z) != size * n:
                    raise ValueError("Encoder returned unexpected token count")
                rows.append(z.clone())
            log(stage="encoder", arm=armed.read_text(), size=size, length=n,
                changed=delta(rows[0][n:], rows[1][n:]), **compare(rows, n, target))
        return hidden

    model.get_audio_feature = audio


def project(layer, fb, hidden, positions):
    raw = layer.qkv_proj(hidden)[0].clone()
    _, k, v = layer.forward_prepare_native(positions, hidden, fb)
    return raw, torch.cat([t.reshape(len(hidden), -1) for t in (k, v)], dim=1)


def eager(runner, fb, args, kwargs, layer, data):
    def start(module, inputs, named):
        data["x"] = (named["hidden_states"] if "hidden_states" in named else inputs[1]).clone()
        data["p"] = (named["positions"] if "positions" in named else inputs[0]).clone()

    def packed(module, inputs, out):
        data["raw"] = out[0].clone()

    def kv(module, inputs):
        data["kv"] = torch.cat([v.reshape(len(fb.out_cache_loc), -1) for v in inputs[1:3]], 1).clone()

    hooks = [layer.register_forward_pre_hook(start, with_kwargs=True),
             layer.qkv_proj.register_forward_hook(packed),
             layer.attn.register_forward_pre_hook(kv)]
    saved = runner.prefill_cuda_graph_runner
    try:
        runner.prefill_cuda_graph_runner = None
        return original(runner, fb, *args, **kwargs)
    finally:
        runner.prefill_cuda_graph_runner = saved
        for hook in hooks:
            hook.remove()


def forward(self, forward_batch, *args, **kwargs):
    fb = forward_batch
    if not armed.exists() or not fb.forward_mode.is_extend():
        return original(self, fb, *args, **kwargs)
    arm = armed.read_text()
    if arm == "setup":
        if not hasattr(self, "_neighbor_probe"):
            install_audio_probe(self.model)
            self._neighbor_probe = True
        return original(self, fb, *args, **kwargs)
    if fb.batch_size != 1:
        raise ValueError("Serialize controls, only the shadow inputs are batched")
    pool = self.token_to_kv_pool
    slots = fb.out_cache_loc.long().clone()

    def read():
        return torch.cat([buf.index_select(0, slots).flatten(1)
                          for buf in (pool.k_buffer[0], pool.v_buffer[0])], dim=1)

    if arm.startswith("G"):
        result = original(self, fb, *args, **kwargs)
        log(stage="normal", arm=arm, graph=bool(getattr(result, "can_run_graph", False)),
            cache_vs_eager=delta(read(), reference[arm[1:]]))
        return result

    layer = self.model.language_model.model.layers[0].self_attn
    data = {}
    result = eager(self, fb, args, kwargs, layer, data)
    saved = read()
    reference[arm] = saved
    x, p = data["x"], data["p"]
    n = len(x)
    if n != len(slots) or p.shape[-1] != n or slots.unique().numel() != n:
        raise ValueError("Expected one contiguous prompt with distinct output slots")
    for size in (2, 3, 4):
        raw, kv = [], []
        for shift in (7, -11, -11, 7):
            group = torch.cat([x] + [x.roll(shift * i, 0) for i in range(1, size)])
            qkv, pair = project(layer, fb, group, torch.cat([p] * size, -1))
            raw.append(qkv[:n].clone())
            kv.append(pair[:n].clone())
        log(stage="prefill", arm=arm, size=size, length=n,
            raw=compare(raw, n, data["raw"]), kv=compare(kv, n, data["kv"]),
            written=delta(data["kv"], saved))
    return result


ModelRunner.forward = forward
