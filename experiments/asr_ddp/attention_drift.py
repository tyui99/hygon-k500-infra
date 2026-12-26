"""One-batch Qwen3-ASR attention drift probe. Emits scalar diagnostics only."""

import argparse
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from train import emit, load_model, prepare_data, select, snapshot, tensor_difference


def relative(ref, val):
    denominator = ref.float().norm().clamp_min(1e-30)
    return float((ref.float() - val.float()).norm() / denominator)


def replay_local(inputs, grad, mode, dtype):
    """Replay one attention call, holding its incoming vector-Jacobian product seed."""
    xs, mask, scale, _ = inputs
    q, k, v = [x.detach().to(dtype).requires_grad_() for x in xs]
    groups = q.size(1) // k.size(1)
    k_full = k.repeat_interleave(groups, dim=1)
    v_full = v.repeat_interleave(groups, dim=1)
    if mode == "eager":
        scores = (q @ k_full.transpose(-1, -2)) * scale
        if mask is not None:
            if mask.dtype == torch.bool:
                raise ValueError("Expected the eager additive mask")
            scores = scores.float() + mask.float()
        prob = scores.softmax(-1, dtype=torch.float32)
        out = prob.to(dtype) @ v_full
    else:
        # SDPA boolean True denotes an allowed entry. Capture already includes the causal mask.
        keep = None if mask is None else mask == 0
        ctx = sdpa_kernel(SDPBackend.MATH) if mode == "math" else nullcontext()
        with ctx:
            out = F.scaled_dot_product_attention(
                q, k_full, v_full, attn_mask=keep, dropout_p=0.0, is_causal=False, scale=scale
            )
    out = out.transpose(1, 2).contiguous()
    return (out.detach(), *torch.autograd.grad(out, (q, k, v), grad.to(dtype)))


def audio_delta(inputs, grad, eager, sdpa, high):
    """Perturb only the row reduction D in dS = P * (dP - D)."""
    xs, mask, scale, _ = inputs
    q, k, v = (t.float() for t in xs)
    if mask is not None or q.size(1) != k.size(1):
        raise ValueError("Expected one unmasked audio chunk with equal head counts")
    upstream = grad.float().transpose(1, 2)
    p = ((q @ k.transpose(-1, -2)) * scale).softmax(-1)
    dp = upstream @ v.transpose(-1, -2)
    d = (p * dp).sum(-1, keepdim=True)

    def project(delta):
        return ((p * (dp - delta)) @ k) * scale

    reference = project(d)
    emit(check="analytic_dq", relative=relative(high[1], reference))
    for name, out in (("fp32", high[0]), ("rounded", high[0].bfloat16()),
                      ("sdpa", sdpa[0]), ("eager", eager[0])):
        delta = (out.float().transpose(1, 2) * upstream).sum(-1, keepdim=True)
        dq = project(delta)
        emit(output=name, delta_relative=relative(d, delta),
             dq_vs_analytic=relative(reference, dq), dq_vs_sdpa=relative(sdpa[1], dq))


def inspect_branch(branch, inputs, grad):
    eager = replay_local(inputs, grad, "eager", torch.bfloat16)
    high = replay_local(inputs, grad, "eager", torch.float32)
    if not torch.equal(eager[0], inputs[3]):
        raise RuntimeError("Replayed eager output differs from the recorded call")
    for mode in ("sdpa", "math"):
        cur = replay_local(inputs, grad, mode, torch.bfloat16)
        emit(branch=branch, mode=mode,
             vs_eager=[relative(x, y) for x, y in zip(eager, cur, strict=True)],
             vs_fp32=[relative(x, y) for x, y in zip(high, cur, strict=True)])
        if branch == "audio" and mode == "sdpa":
            audio_delta(inputs, grad, eager, cur, high)
    fp = replay_local(inputs, grad, "sdpa", torch.float32)
    emit(branch=branch, cross_fp32=[relative(x, y) for x, y in zip(high, fp, strict=True)])
    if branch == "text":
        mask = inputs[1]
        if mask is None or mask.ndim != 4 or mask.size(1) != 1:
            raise ValueError('Expected the Qwen3 text additive mask')
        blocked = (mask < 0).all(-1)[:, 0]
        blocked_max = float(grad[blocked].abs().max()) if blocked.any() else 0.0
        emit(fully_blocked=int(blocked.sum()), blocked_dout_max=blocked_max,
             valid_output_l2=relative(high[0][~blocked], fp[0][~blocked]))


def main(checkpoint):
    torch.set_num_threads(4)
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Expose one assigned idle device")
    pool, train, _, _ = prepare_data(checkpoint)
    net, initial = load_model(checkpoint, "eager")
    del initial
    net.train()
    generator = torch.Generator().manual_seed(6101)
    rows = torch.tensor(train)[torch.randperm(len(train), generator=generator)[:8]]
    batch = select(pool, rows)
    registry = type(ALL_ATTENTION_FUNCTIONS)
    lookup = registry.get_interface
    audio = net.model.audio_tower
    text = net.model.language_model
    first, upstream = {}, {}

    def observe(self, implementation, *args, **kwargs):
        forward = lookup(self, implementation, *args, **kwargs)

        def wrapped(layer, q, k, v, *extra, **opts):
            is_audio = "Audio" in type(layer).__name__ and not getattr(layer, "is_causal", True)
            branch = "audio" if is_audio else "text"
            key = f"{branch}_{implementation}"
            calls[key] = calls.get(key, 0) + 1
            outputs = forward(layer, q, k, v, *extra, **opts)
            if branch not in saved:
                mask = extra[0] if extra else opts.get("attention_mask")
                saved[branch] = (tuple(x.detach() for x in (q, k, v)), mask,
                                 opts.get("scaling", layer.scaling), outputs[0].detach())
                if mode == "eager":
                    def capture(g):
                        upstream[branch] = g.detach()

                    outputs[0].register_hook(capture)
            return outputs

        return wrapped

    for mode in ("eager", "sdpa", "audio", "text", "eager_repeat", "math_all", "math_audio", "math_text"):
        net.zero_grad(set_to_none=True)
        net.set_attn_implementation("sdpa" if mode in ("sdpa", "math_all") else "eager")
        if mode in ("audio", "text", "math_audio", "math_text"):
            branch = audio if mode.endswith("audio") else text
            if hasattr(branch, "set_attn_implementation"):
                branch.set_attn_implementation("sdpa")
            else:
                branch.config._attn_implementation = "sdpa"
        saved, calls = {}, {}
        torch.manual_seed(61010000)
        scope = sdpa_kernel(SDPBackend.MATH) if mode.startswith("math_") else nullcontext()
        with scope, patch.object(registry, "get_interface", observe):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = net(**batch, use_cache=False).loss
            loss.backward()
        gradients = snapshot(net, gradients=True)
        if not first:
            first = saved
            baseline = gradients
        diff = tensor_difference(baseline, gradients)
        emit(mode=mode, loss=float(loss.detach()), grad_l2=diff["relative_l2"], calls=calls)
        for name, (xs, _, _, out) in saved.items():
            ref = first[name]
            emit(mode=mode, branch=name, qkv_max=[float((a - b).abs().max()) for a, b in zip(xs, ref[0], strict=True)],
                 output_max=float((out - ref[3]).abs().max()))
        del gradients
    for name in ("audio", "text"):
        inspect_branch(name, first[name], upstream[name])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    main(parser.parse_args().checkpoint)
