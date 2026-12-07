# SPDX-License-Identifier: Apache-2.0
"""Route combine for the HY4 experts on gfx908 (FlyDSL): out[m, n] = sum_k y[m*topk + k, n] * w[m, k].

One 256-thread block per token and 2048 columns; each thread owns eight
consecutive columns and streams the route rows as 16-byte fp16 loads. The
reduction reproduces the Triton kernel's order exactly (four lane-local
accumulators a_r = p_r + p_{r+4}, result = ((a0+a1)+a2)+a3, -0.0 cleared,
fp16 store), so the output is bit-identical for fp32 or fp16 route values.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, scf
from flydsl.expr.typing import T

from .tensor_shim import _run_compiled

THREADS = 256
COLS = 8  # per thread


def _raw(value):
    return value.ir_value() if hasattr(value, "ir_value") else value


@cache
def _kernel(topk, y_f16, out_f16):
    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def combine(y: fx.Pointer, w: fx.Pointer, out: fx.Pointer, n: fx.Int32):
        f16x8 = T.vec(8, T.f16)
        f32x8 = T.vec(8, T.f32)
        token = fx.Int32(fx.gpu.block_id("x"))
        tile = fx.Int32(fx.gpu.block_id("y"))
        tid = fx.Int32(fx.gpu.thread_id("x"))
        c = tile * (THREADS * COLS) + tid * COLS
        n64 = n.to(fx.Int64)
        zero8 = fx.Vector.from_elements([fx.Float32(0.0)] * 8)
        def load_route(r):
            # Whole 2048-column tiles only (the wrapper enforces it): unmasked.
            ptr = y + (fx.Int64(token * topk + r) * n64 + c.to(fx.Int64))
            v = fx.Vector(llvm.load(f16x8 if y_f16 else f32x8, ptr.llvm_ptr, alignment=16))
            vals = [v[i].to(fx.Float32) if y_f16 else fx.Float32(v[i]) for i in range(8)]
            wt = fx.Float32((w + token * topk + r).load())
            return [vals[i] * wt for i in range(8)]

        def add(a, p):
            return fx.Vector.from_elements([a[i] + p[i] for i in range(8)])

        # topk == 8: the four lane-local accumulators of the Triton kernel, unrolled.
        p0, p1, p2, p3 = load_route(0), load_route(1), load_route(2), load_route(3)
        p4, p5, p6, p7 = load_route(4), load_route(5), load_route(6), load_route(7)
        acc = [add(add(zero8, p0), p4), add(add(zero8, p1), p5), add(add(zero8, p2), p6), add(add(zero8, p3), p7)]
        res = [((acc[0][i] + acc[1][i]) + acc[2][i]) + acc[3][i] for i in range(8)]
        res = [fx.Float32(arith.select(_raw(res[i] == fx.Float32(0.0)), fx.Float32(0.0).ir_value(), _raw(res[i]))) for i in range(8)]
        optr = out + (fx.Int64(token) * n64 + c.to(fx.Int64))
        if out_f16:
            llvm.store(fx.Vector.from_elements([fx.Float16(res[i]) for i in range(8)]).ir_value(), optr.llvm_ptr, alignment=16)
        else:
            llvm.store(fx.Vector.from_elements(res).ir_value(), optr.llvm_ptr, alignment=16)

    @flyc.jit
    def launch(y: fx.Pointer, w: fx.Pointer, out: fx.Pointer, n: fx.Int32, tokens: fx.Int32, tiles: fx.Int32, stream: fx.Stream):
        combine(y, w, out, n).launch(grid=(tokens, tiles, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


def moe_combine(y, weights, dtype=torch.float16, out=None):
    """y: [m*topk, n] fp16 or fp32; weights: [m, topk] fp32; returns [m, n] of dtype."""
    m, topk = weights.shape
    n = y.shape[1]
    if n % (THREADS * COLS):
        raise ValueError(f"combine needs n a multiple of {THREADS * COLS}, got {n}")
    if out is None:
        out = torch.empty((m, n), dtype=dtype, device=y.device)
    launch = _kernel(topk, y.dtype == torch.float16, out.dtype == torch.float16)
    ptrs = [flyc.from_c_void_p(fx.Float16 if y.dtype == torch.float16 else fx.Float32, y.data_ptr(), assumed_align=16),
            flyc.from_c_void_p(fx.Float32, weights.data_ptr(), assumed_align=4),
            flyc.from_c_void_p(fx.Float16 if out.dtype == torch.float16 else fx.Float32, out.data_ptr(), assumed_align=16)]
    _run_compiled(launch, *ptrs, n, m, n // (THREADS * COLS), fx.Stream(torch.cuda.current_stream(y.device)))
    return out
