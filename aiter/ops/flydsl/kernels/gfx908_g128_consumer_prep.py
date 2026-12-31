# SPDX-License-Identifier: Apache-2.0
"""gfx908 helpers for the Q8_0 to GS128 INT8 activation consumer path.

``q8_g128_scales`` derives the per-group weight scale a packed Q8_0 GEMM
consumes: for each row and 128-channel group it decodes the four Q8_0 blocks,
takes the largest absolute dequantized weight and divides by 127 (clamped at
1e-30). ``scale_cast`` widens the fused all-reduce/norm/quant provider's fp16
activation scales to the fp32 layout the packed GEMM reads.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, scf
from flydsl.expr.typing import T

from .gfx908_g128_swiglu import _shuffle_xor
from .tensor_shim import _run_compiled

Q8_THREADS = 256
CAST_THREADS = 256


def _fmax(a, b):
    return fx.Float32(arith.maximumf(a.ir_value(), b.ir_value()))


def _fabs(x):
    return fx.Float32(fx.math.absf(x.ir_value()))


def _q8_group(weight, row, blocks, group, lane):
    block = lane >> 4
    offset = (
        (row * blocks + group * fx.Int32(4) + block) * fx.Int32(34)
    )
    scale_bits = llvm.load(
        T.f16, (weight + fx.Int64(offset)).llvm_ptr, alignment=2
    )
    scale = fx.Float32(fx.Float16(scale_bits))
    pair = (lane & fx.Int32(15)) * fx.Int32(2)
    code0 = llvm.load(
        T.i8, (weight + fx.Int64(offset + fx.Int32(2) + pair)).llvm_ptr
    )
    code1 = llvm.load(
        T.i8, (weight + fx.Int64(offset + fx.Int32(3) + pair)).llvm_ptr
    )
    a0 = _fabs(fx.Float32(fx.Int8(code0))) * scale
    a1 = _fabs(fx.Float32(fx.Int8(code1))) * scale
    return _fmax(a0, a1)


@cache
def _scales_kernel():
    @flyc.kernel(name="aiter_q8_g128_scales_gfx908")
    def scales_kernel(
        weight: fx.Pointer,
        scales: fx.Pointer,
        rows: fx.Int32,
        blocks: fx.Int32,
        groups: fx.Int32,
    ):
        tid = fx.Int32(fx.gpu.thread_id("x"))
        wave = tid >> 6
        lane = tid & fx.Int32(63)
        group = fx.Int32(fx.gpu.block_id("x")) * fx.Int32(4) + wave
        row = fx.Int32(fx.gpu.block_id("y"))
        live = (group < groups) & (row < rows)
        guard = scf.IfOp(live.ir_value())
        with ir.InsertionPoint(guard.then_block):
            peak = _q8_group(weight, row, blocks, group, lane)
            for distance in (1, 2, 4, 8, 16, 32):
                peak = _fmax(peak, _shuffle_xor(peak, lane, distance))
            scale = _fmax(
                peak / fx.Float32(127.0), fx.Float32(1.0e-30)
            )
            writer = scf.IfOp((lane == fx.Int32(0)).ir_value())
            with ir.InsertionPoint(writer.then_block):
                index = row * groups + group
                llvm.store(
                    scale.ir_value(),
                    (scales + fx.Int64(index)).llvm_ptr,
                    alignment=4,
                )
                scf.YieldOp([])
            scf.YieldOp([])

    @flyc.jit
    def launch(
        weight: fx.Pointer,
        scales: fx.Pointer,
        rows: fx.Int32,
        blocks: fx.Int32,
        groups: fx.Int32,
        grid_x: fx.Int32,
        width: fx.Int32,
        stream: fx.Stream,
    ):
        scales_kernel(weight, scales, rows, blocks, groups).launch(
            grid=(grid_x, rows, 1),
            block=(width, 1, 1),
            stream=stream,
        )

    return launch


@cache
def _cast_kernel():
    @flyc.kernel(name="aiter_g128_scale_cast_gfx908")
    def cast_kernel(source: fx.Pointer, target: fx.Pointer, count: fx.Int32):
        tid = fx.Int32(fx.gpu.block_id("x")) * fx.Int32(CAST_THREADS) + fx.Int32(
            fx.gpu.thread_id("x")
        )
        live = tid < count
        guard = scf.IfOp(live.ir_value())
        with ir.InsertionPoint(guard.then_block):
            at = (source + fx.Int64(tid)).llvm_ptr
            value = llvm.load(T.f16, at, alignment=2)
            llvm.store(
                fx.Float32(fx.Float16(value)).ir_value(),
                (target + fx.Int64(tid)).llvm_ptr,
                alignment=4,
            )
            scf.YieldOp([])

    @flyc.jit
    def launch(
        source: fx.Pointer,
        target: fx.Pointer,
        count: fx.Int32,
        grid_x: fx.Int32,
        width: fx.Int32,
        stream: fx.Stream,
    ):
        cast_kernel(source, target, count).launch(
            grid=(grid_x, 1, 1), block=(width, 1, 1), stream=stream
        )

    return launch


def q8_g128_scales(weight: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """Compute [rows, k/128] fp32 weight group scales from packed Q8_0 rows."""
    if weight.dtype not in (torch.int8, torch.uint8) or k % 128 or rows <= 0:
        raise ValueError("expected packed Q8_0 weights with K a multiple of 128")
    blocks = k // 32
    groups = k // 128
    out = torch.empty((rows, groups), dtype=torch.float32, device=weight.device)
    grid_x = (groups + 3) // 4
    ptrs = [
        flyc.from_c_void_p(fx.Int8, weight.data_ptr(), assumed_align=1),
        flyc.from_c_void_p(fx.Float32, out.data_ptr(), assumed_align=4),
        rows,
        blocks,
        groups,
        grid_x,
        Q8_THREADS,
        fx.Stream(torch.cuda.current_stream(weight.device)),
    ]
    _run_compiled(_scales_kernel(), *ptrs)
    return out


def g128_scale_cast(source: torch.Tensor, target: torch.Tensor) -> None:
    """Widen fp16 G128 activation scales to fp32 in place."""
    if source.dtype != torch.float16 or target.dtype != torch.float32:
        raise ValueError("expected fp16 source and fp32 target scales")
    count = source.numel()
    if target.numel() < count:
        raise ValueError("scale target is too small")
    if count == 0:
        return
    grid_x = (count + CAST_THREADS - 1) // CAST_THREADS
    ptrs = [
        flyc.from_c_void_p(fx.Float16, source.data_ptr(), assumed_align=2),
        flyc.from_c_void_p(fx.Float32, target.data_ptr(), assumed_align=4),
        count,
        grid_x,
        CAST_THREADS,
        fx.Stream(torch.cuda.current_stream(source.device)),
    ]
    _run_compiled(_cast_kernel(), *ptrs)
