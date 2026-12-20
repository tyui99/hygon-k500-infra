"""ABBA comparison of fixed microbatch shape or FP32 weight gradients at global batch 128."""
import argparse
import json
import os
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist

from train import run, sync
from cycle import Block


def main(output, wgrad):
    rank = int(os.environ.get("RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world not in (1, 2) or torch.cuda.device_count() != world:
        raise RuntimeError("Expose exactly one or two allocated K500 cards")
    torch.cuda.set_device(int(os.environ.get("LOCAL_RANK", "0")))
    prop = torch.cuda.get_device_properties(torch.cuda.current_device())
    if not prop.gcnArchName.startswith("gfx928") or prop.multi_processor_count != 120:
        raise RuntimeError("Requires K500SM_AI")
    torch.set_num_threads(1)
    if world == 2:
        dist.init_process_group("nccl", timeout=timedelta(seconds=90))
    try:
        if wgrad:
            from wgrad import FP32WeightGradBlock, verify_candidate

            error = verify_candidate(rank, world)
            print(json.dumps(dict(check="fp32-wgrad", rank=rank, world=world,
                                  fixed_forward_equal=True, max_reference_relative_l2=error)), flush=True)
            order = ("full", "fp32-wgrad", "fp32-wgrad", "full")
        else:
            order = ("full", "fixed64", "fixed64", "full") if world == 1 else ("fixed64", "fixed64")
        if rank == 0:
            for mode in set(order):
                (output / mode).mkdir(parents=True, exist_ok=False)
        sync(world)
        for seed in (6101, 6301):
            references = {}
            for mode in order:
                block_type = FP32WeightGradBlock if mode == "fp32-wgrad" else Block
                value = run(seed, True, 25, rank, world, 128, 64 if mode == "fixed64" else None, block_type)
                if rank == 0:
                    row, losses, delta = value
                    if not torch.isfinite(losses).all() or not torch.isfinite(delta).all():
                        raise RuntimeError("Nonfinite trajectory")
                    if mode not in references:
                        references[mode] = (losses, delta)
                        torch.save(dict(losses=losses, delta=delta), output / mode / f"{seed}.pt")
                    ref_loss, ref_delta = references[mode]
                    row.update(mode=mode, same_loss=torch.equal(losses, ref_loss),
                               same_update=torch.equal(delta, ref_delta),
                               final_validation_loss=float(losses[-1]))
                    print(json.dumps(row), flush=True)
                sync(world)
    finally:
        if world == 2:
            dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wgrad", action="store_true", help="Compare BF16 and FP32-output weight gradients")
    args = parser.parse_args()
    main(args.output, args.wgrad)
