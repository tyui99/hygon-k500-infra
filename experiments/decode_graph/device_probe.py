"""Count HIP replay calls under SGLang 1.0 Decode in a private TP1 worker."""
import mmap
import os
import sys
from pathlib import Path

import torch


def _install():
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import DecodeCudaGraphRunner

    path = Path(os.environ["K100_TRACE_LAYER"]) / f"counts.{os.getpid()}"
    with path.open("xb+") as file:
        file.truncate(8 * 10)
        counts = memoryview(mmap.mmap(file.fileno(), 0)).cast("Q")

    original = ModelRunner.forward
    replay = torch.cuda.CUDAGraph.replay
    active = 0

    def forward(self, forward_batch, *args, **kwargs):
        nonlocal active
        if not forward_batch.forward_mode.is_decode():
            return original(self, forward_batch, *args, **kwargs)
        old = active
        active = min(4, forward_batch.batch_size)  # 4 means 4+ active rows
        counts[active] += 1
        try:
            return original(self, forward_batch, *args, **kwargs)
        finally:
            active = old

    def counted(self, *args, **kwargs):
        result = replay(self, *args, **kwargs)
        if active:
            frame = sys._getframe(1)
            while frame:
                if frame.f_code is DecodeCudaGraphRunner.execute.__code__:
                    counts[5 + active] += 1
                    break
                frame = frame.f_back
        return result

    ModelRunner.forward = forward
    torch.cuda.CUDAGraph.replay = counted


_install()
