"""K500 audio attention backward: screen full gradients before timing a candidate."""

import argparse
import math
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from train import compare, emit, load_model, prepare_data, run_arm, select, snapshot, tensor_difference


class AudioRows(torch.autograd.Function):
    """BF16, unmasked audio segments. Rebuild probabilities without saving an attention matrix."""

    @staticmethod
    def forward(ctx, q, k, v, scale, mode):
        if q.shape != k.shape or q.shape != v.shape or any(t.dtype != torch.bfloat16 for t in (q, k, v)):
            raise ValueError("Expected equal BF16 Q/K/V shapes")
        ctx.scale = scale
        ctx.mode = mode
        ctx.save_for_backward(q, k, v)
        scores = (q @ k.transpose(-1, -2)) * scale
        return scores.softmax(-1, dtype=torch.float32).to(q.dtype) @ v

    @staticmethod
    def backward(ctx, dy):
        q, k, v = ctx.saved_tensors
        scale = ctx.scale
        with torch.autocast("cuda", enabled=False):
            if ctx.mode == "checkpoint":
                with torch.enable_grad():
                    leaves = [t.detach().requires_grad_() for t in (q, k, v)]
                    q0, k0, v0 = leaves
                    scores = (q0 @ k0.transpose(-1, -2)) * scale
                    out = scores.softmax(-1, dtype=torch.float32).to(q.dtype) @ v0
                    dq, dk, dv = torch.autograd.grad(out, leaves, dy)
                return dq, dk, dv, None, None
            width = q.size(-2) if ctx.mode == "delta32" else 32
            dk = torch.zeros_like(k, dtype=torch.float32)
            dv = torch.zeros_like(v, dtype=torch.float32)
            dq = []
            for start in range(0, q.size(-2), width):
                x = q[:, :, start:start + width]
                g = dy[:, :, start:start + width]
                logits = (x @ k.transpose(-1, -2)) * scale
                p = logits.softmax(-1, dtype=torch.float32)
                if ctx.mode == "tiled":
                    dp = g.float() @ v.float().transpose(-1, -2)
                else:
                    dp = (g @ v.transpose(-1, -2)).float()
                if ctx.mode == "native_tiled":
                    ds = torch._softmax_backward_data(dp, p, -1, torch.float32)
                else:
                    delta = (p * dp).sum(-1, keepdim=True)
                    ds = p * (dp - delta)
                # The baseline casts before multiplying by scale.
                dz = ds.to(q.dtype) * scale
                dq.append(dz @ k)
                dk.add_((dz.transpose(-1, -2) @ x).float())
                dv.add_((p.to(v.dtype).transpose(-1, -2) @ g).float())
        return torch.cat(dq, 2), dk.to(k.dtype), dv.to(v.dtype), None, None


def audio_policy(mode):
    """Intercept the training process only. Delegate every text attention call."""
    registry = type(ALL_ATTENTION_FUNCTIONS)
    original = registry.get_interface

    def intercept(obj, implementation, *args, **kwargs):
        native = original(obj, implementation, *args, **kwargs)

        def wrapped(layer, q, k, v, *extra, **opts):
            if mode == "eager" or "Audio" not in type(layer).__name__:
                return native(layer, q, k, v, *extra, **opts)
            mask = extra[0] if extra else opts.get("attention_mask")
            if implementation != "eager" or opts.get("dropout", 0) or mask is not None:
                raise ValueError("Expected eager audio without mask or dropout")
            out = AudioRows.apply(q, k, v, opts.get("scaling", layer.scaling), mode)
            return out.transpose(1, 2).contiguous(), None

        return wrapped

    return patch.object(registry, "get_interface", intercept)


def screen(net, dataset):
    pool, train, _, _ = dataset
    rng = torch.Generator().manual_seed(6101)
    indices = torch.tensor(train)[torch.randperm(len(train), generator=rng)[:8]]
    data = select(pool, indices)
    reference = None
    net.train()
    for mode in ("eager", "delta32", "tiled", "native_tiled", "checkpoint", "eager"):
        net.zero_grad(set_to_none=True)
        torch.manual_seed(61010000)
        with audio_policy(mode):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = net(**data, use_cache=False).loss
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            loss.backward()
        grad = snapshot(net, gradients=True)
        if reference is None:
            reference = grad
        diff = tensor_difference(reference, grad)
        emit(mode=mode, loss=float(loss.detach()), grad_rel=diff["relative_l2"], n=diff["unequal"])
        del grad


def paired(net, initial, data):
    pool, train, holdout, counts = data
    keys = ("train_relative_max", "validation_relative", "update_relative_l2", "grad_relative_l2")

    def run(seed, order, steps, gate):
        base = None
        valid = True
        for arm, mode in enumerate(order):
            with audio_policy(mode):
                stat, result = run_arm(
                    net, initial, pool, counts, train, holdout, 0, 1, seed, steps, 8, 8, 25, "fixed"
                )
            if base is None:
                base = result
            else:
                diff = compare(base, result, initial)
                ok = all(math.isfinite(diff[k]) and diff[k] <= 1e-3 for k in keys)
                emit(seed=seed, arm=arm, policy=mode, stage="gate" if gate else "repeat", passed=ok, **diff)
                valid &= ok
            if not gate:
                yield stat, mode, valid
            del result
        if gate:
            yield None, None, valid

    for seed in (6101, 6301):
        _, _, ok = next(run(seed, ["eager", "checkpoint", "eager"], 6, True))
        if not ok:
            raise RuntimeError("Numerical gate failed")
    emit(stage="gate_pass")
    for seed in (6101, 6301):
        order = ["eager", "checkpoint", "checkpoint", "eager"]
        if seed == 6301:
            order.reverse()
        for arm, (row, policy, passed) in enumerate(run(seed, order, 12, False)):
            if not passed:
                raise RuntimeError("Repeat drift; reject timing")
            emit(stage="timing", policy=policy, arm=arm, **row)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("--phase", choices=("screen", "paired"), default="screen")
    args = parser.parse_args()
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose exactly one allocated idle device")
    torch.set_num_threads(4)
    data = prepare_data(args.model)
    network, state = load_model(args.model, "eager")
    if args.phase == "screen":
        screen(network, data)
    else:
        paired(network, state, data)
