"""Time the deterministic training profile with an unchanged native optimizer."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from statistics import median

import torch

from whisper import backbone, features, run


def measure(checkpoint, steps):
    if torch.are_deterministic_algorithms_enabled():
        raise ValueError("Start a fresh process with the default algorithm policy")
    pool = features()
    torch.manual_seed(6101)
    net = backbone(checkpoint)
    initial = {k: v.clone() for k, v in net.state_dict().items()}
    net.cuda()
    order = "ADDA" if steps == 64 else "ADDADAAD"
    for i, arm in enumerate(order):
        enabled = arm == "D"
        flags = torch.backends.cudnn.flags(deterministic=True, benchmark=False) if enabled else nullcontext()
        torch.use_deterministic_algorithms(enabled)
        try:
            with flags:
                net.zero_grad(set_to_none=True)
                net.load_state_dict(initial)
                torch.manual_seed(6101)
                stats, snapshot = run(net.train(), pool, "foreach", steps)
                del snapshot
                if torch.are_deterministic_algorithms_enabled() != enabled:
                    raise RuntimeError("Algorithm policy changed inside the arm")
        finally:
            torch.use_deterministic_algorithms(False)
        timed = stats.pop("rows")[8:]
        print(json.dumps(dict(arm=arm, order=i + 1, steps=steps, wall_ms=stats["wall_ms"],
                              update_ms=median(r["update_ms"] for r in timed),
                              device_ms=median(r["total_ms"] for r in timed),
                              holdout=stats["holdout"]), allow_nan=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--steps", type=int, choices=(24, 64), default=24)
    args = parser.parse_args()
    measure(args.checkpoint, args.steps)
