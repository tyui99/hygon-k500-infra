"""Reproduce a backward-only padding ablation on a single assigned K500.

Research use only. One process, eager mode, one backward traversal per graph.
"""

import math
import sys
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

from loss_micro import head_mode
from train import compare, emit, load_model, prepare_data, run_arm


class BackwardRows(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.count=0

    def __torch_dispatch__(self, op, types, args=(), kwargs=None):
        if op == torch.ops.aten.mm.default:
            x, w = args
            if (x.shape == (1650, 3072) and w.shape == (3072, 1024)
                and x.is_contiguous() and w.is_contiguous() and x.dtype == w.dtype == torch.bfloat16):
                self.count += 1
                # Preserve K and row strides. Extend only M.
                return torch.mm(F.pad(x, (0, 0, 0, 14)), w)[:1650]
        return op(*args, **(kwargs or {}))


@contextmanager
def repack(net, order):
    counter = [0]
    if order == 'base':
        yield counter
        return
    handles = []

    def target(module, inputs, out):
        if not torch.is_grad_enabled():
            return
        grad = out.grad_fn
        while grad.name().startswith(('ViewBackward', 'UnsafeViewBackward', '_UnsafeViewBackward')):
            grad = grad.next_functions[0][0]
        if not grad.name().startswith('MmBackward'):
            raise RuntimeError('Expected the native bias-free linear mm node')
        ctx = BackwardRows()

        def before(incoming):
            ctx.__enter__()

        def after(inputs, outputs):
            ctx.__exit__(None, None, None)
            if ctx.count != 1:
                raise RuntimeError('Expected one contiguous dX matmul in this node')
            counter[0] += ctx.count

        grad.register_prehook(before)
        grad.register_hook(after)

    try:
        for block in net.model.language_model.layers:
            for proj in (block.mlp.gate_proj, block.mlp.up_proj):
                handles.append(proj.register_forward_hook(target))
        yield counter
    finally:
        for hook in handles:
            hook.remove()


def measure(net, init, data):
    pool, train, val, counts = data

    def arm(seed, steps, which):
        with head_mode(net, 'loss_only'), repack(net, which) as hits:
            stat, result = run_arm(net, init, pool, counts, train, val, 0, 1, seed, steps, 12, 6, 25, 'fixed')
        if which == 'pad' and hits[0] != 112 * steps:
            raise ValueError('Unexpected backward matches: '+str(hits[0]))
        return stat, result

    keys = ("train_relative_max", "validation_relative", "update_relative_l2", "grad_relative_l2")
    seeds = (6101, 6301)

    def ok(base, result, where, seed, arm_id):
        diff = compare(base, result, init)
        valid = all(math.isfinite(diff[k]) and diff[k] <= .001 for k in keys)
        emit(stage=where, seed=seed, arm=arm_id, passed=valid, **diff)
        return valid

    passed = True
    for seed in seeds:
        _, base = arm(seed, 2, "base")
        _, trial = arm(seed, 2, "pad")
        passed &= ok(base, trial, 'screen', seed, 1)
        del trial, base
    if not passed:
        emit(stage='rejected')
        return
    for seed in seeds:
        _, base = arm(seed, 6, 'base')
        for n, c in enumerate(['pad', 'base']):
            _, trial = arm(seed, 6, c)
            if not ok(base, trial, 'gate', seed, n+1):
                emit(stage='rejected')
                return
            del trial
        del base
    emit(stage='passed')
    pending = []
    for seed in seeds:
        order = ['base', 'pad', 'pad', 'base']
        if seed == seeds[-1]:order=['pad', 'base', 'base', 'pad']
        ref = None
        for pos, mode in enumerate(order):
            row, trial = arm(seed, 12, mode)
            if ref is None:
                ref = trial
            elif not ok(ref, trial, 'repeat', seed, pos):
                raise RuntimeError("numerical drift, discard timings")
            pending.append(dict(stage='timing', arm=pos, policy=mode, **row))
            del trial
        del ref
    for row in pending:
        emit(**row)

if __name__ == '__main__':
    if torch.cuda.device_count() != 1:
        raise RuntimeError("one card only")
    torch.set_num_threads(4)
    path = Path(sys.argv[1])
    data = prepare_data(path)
    net, init = load_model(path, "eager")
    measure(net, init, data)
