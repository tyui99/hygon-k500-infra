"""Isolate gradient variability before AdamW runs. Use the pinned 16 clips offline."""
import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import torch

from whisper import backbone, features, loss


def repeated_backward(model, inputs, deterministic):
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    model.zero_grad(set_to_none=True)
    torch.manual_seed(6101)
    objective = loss(model, inputs, torch.tensor([0, 9], device="cuda"))
    objective.backward(retain_graph=True)
    original = {name: p.grad.detach().clone() for name, p in params.items()}
    changed = set()
    counts = []
    peak = 0.0
    for trial in range(3):
        model.zero_grad(set_to_none=True)
        objective.backward(retain_graph=trial < 2)
        different = 0
        for name, p in params.items():
            delta = (p.grad - original[name]).abs().max().item()
            if delta:
                changed.add(name)
                different += 1
                peak = max(peak, delta)
        counts.append(different)
    return {
        "deterministic": deterministic,
        "loss": objective.item(),
        "trainable": len(params),
        "changed_names": sorted(changed),
        "different_counts": counts,
        "peak_abs": peak,
    }


def check(root):
    inputs = features()
    torch.manual_seed(6101)
    net = backbone(root).cuda().train()
    initial = torch.are_deterministic_algorithms_enabled()
    try:
        for enabled in (False, True):
            flags = (torch.backends.cudnn.flags(deterministic=True, benchmark=False)
                     if enabled else nullcontext())
            torch.use_deterministic_algorithms(enabled)
            with flags:
                report = repeated_backward(net, inputs, enabled)
                print(json.dumps(report, allow_nan=False), flush=True)
    finally:
        torch.use_deterministic_algorithms(initial)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    check(parser.parse_args().checkpoint)
