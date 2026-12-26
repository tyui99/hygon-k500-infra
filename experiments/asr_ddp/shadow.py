"""Replay native AdamW with the same weights, and feed its gradients to a shadow."""
import argparse
import json
from pathlib import Path

import torch

from matched import MatchedAdamW
from whisper import backbone, features, loss


def max_diff(ref, alt):
    return max((x - y).abs().max().item() for x, y in zip(ref, alt, strict=True))


def diagnose(root, baseline):
    data = features()
    torch.manual_seed(6101)
    net = backbone(root).cuda().train()
    torch.manual_seed(6101)
    native = [p for p in net.parameters() if p.requires_grad]
    shadow = [p.detach().clone() for p in native]
    ref = torch.optim.AdamW(native, lr=1e-5, foreach=True, fused=False)
    opt = MatchedAdamW(shadow, lr=1e-5)
    with baseline.open() as stream:
        saved = json.loads(stream.readline())
    if saved["mode"] != "foreach" or len(saved["rows"]) != 64:
        raise ValueError("Expected a 64-step foreach reference")
    for step, row in enumerate(saved["rows"], start=1):
        i = step - 1
        ids = torch.tensor([i % 6, 8 + (5 * i + 1) % 6], device="cuda")
        ref.zero_grad(set_to_none=True)
        v = loss(net, data, ids)
        v.backward()
        for a, b in zip(native, shadow, strict=True):
            b.grad = a.grad
        ref.step()
        opt.step()
        first = [ref.state[p]["exp_avg"] for p in native]
        second = [ref.state[p]["exp_avg_sq"] for p in native]
        print(json.dumps(dict(step=step, repeat_loss_abs=abs(row["loss"] - v.item()),
                             p=max_diff(native, shadow), m=max_diff(first, opt.first),
                             v=max_diff(second, opt.second)), allow_nan=False), flush=True)
        opt.zero_grad(set_to_none=True)
    with torch.inference_mode():
        hold = loss(net.eval(), data, torch.tensor([6, 7, 14, 15], device="cuda"))
    print(json.dumps(dict(repeat_holdout_diff=abs(hold.item() - saved["holdout"]))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("baseline", type=Path)
    args = parser.parse_args()
    diagnose(args.checkpoint, args.baseline)
