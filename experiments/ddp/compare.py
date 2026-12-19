"""Compare private single-card and DDP baseline results without exporting tensors."""
import argparse
import json
from pathlib import Path

import torch

STEPS = 128


def compare(single, ddp):
    a = torch.load(single, map_location="cpu", weights_only=True)
    b = torch.load(ddp, map_location="cpu", weights_only=True)
    if a["losses"].shape != (STEPS + STEPS // 16,) or a["losses"].shape != b["losses"].shape or a["delta"].shape != b["delta"].shape:
        raise ValueError("Mismatched experiment shape")
    if not all(torch.isfinite(run[key]).all() for run in (a, b) for key in ("losses", "delta")):
        raise ValueError("Nonfinite training")
    relative = (a["losses"] - b["losses"]).abs() / a["losses"].abs().clamp_min(1e-12)
    return dict(
        train_relative_max=float(relative[:STEPS].max()),
        validation_relative_max=float(relative[STEPS:].max()),
        final_validation_relative=float(relative[-1]),
        update_relative_l2=float((a["delta"] - b["delta"]).norm() / a["delta"].norm().clamp_min(1e-12)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("single", type=Path)
    parser.add_argument("ddp", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for seed in (6101, 6301):
        print(json.dumps(dict(seed=seed, **compare(args.single / f"{seed}.pt",
                                                args.ddp / f"{seed}.pt"))))
