# SPDX-License-Identifier: Apache-2.0
"""INT8 G128 paged KV-cache writer for gfx908 (FlyDSL).

The cache cell is the packed QSA layout: [blocks, heads, block, 2*half] int8
where half is 16-byte aligned and each half holds the 256 (or generic
multiple-of-128) codes followed by one fp16 scale per 128-channel group. One
64-lane wave writes one (token, head, 128-channel group) with the same
fp16-rounded scale and half-away-from-zero rounding as the Triton G128 writer.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, scf
from flydsl.expr.typing import T

from .gfx908_g128_swiglu import _shuffle_xor
from .tensor_shim import _run_compiled

THREADS = 64


def _maximum(a, b):
    return fx.Float32(arith.maximumf(a.ir_value(), b.ir_value()))


def _minimum(a, b):
    return fx.Float32(arith.minimumf(a.ir_value(), b.ir_value()))


def _group_quant(lo, hi, lane):
    peak = _maximum(fx.Float32(fx.math.absf(lo)), fx.Float32(fx.math.absf(hi)))
    for distance in (1, 2, 4, 8, 16, 32):
        peak = _maximum(peak, _shuffle_xor(peak, lane, distance))
    scale = _maximum(peak / fx.Float32(127.0), fx.Float32(1e-6))
    s16 = fx.Float32(fx.Float16(scale))
    inv = fx.Float32(1.0) / s16

    def quant(value):
        q = value * inv
        shifted = scf.IfOp(
            (q >= fx.Float32(0.0)).ir_value(),
            results_=[T.f32],
            has_else=True,
        )
        with ir.InsertionPoint(shifted.then_block):
            scf.YieldOp([(q + fx.Float32(0.5)).ir_value()])
        with ir.InsertionPoint(shifted.else_block):
            scf.YieldOp([(q - fx.Float32(0.5)).ir_value()])
        rounded = fx.Float32(shifted.results[0])
        clamped = _minimum(_maximum(rounded, fx.Float32(-128.0)), fx.Float32(127.0))
        return fx.Int32(clamped)

    return quant(lo), quant(hi), s16


def _write_half(
    cache, cache16, source, tok, head, group, slot, fields, head_dim, half, side
):
    head_count, block_size, stride_tok, stride_head = fields
    lane = fx.Int32(fx.gpu.thread_id("x"))
    i64 = fx.Int64
    block64 = i64(block_size)
    blk = slot // block64
    off = slot - blk * block64
    base = ((blk * i64(head_count) + i64(head)) * block64 + off) * (
        i64(2) * i64(half)
    ) + i64(side) * i64(half)
    src = (
        i64(tok) * stride_tok
        + i64(head) * stride_head
        + i64(group) * i64(128)
        + i64(lane)
    )
    lo = fx.Float32(source[src])
    hi = fx.Float32(source[src + i64(64)])
    q0, q1, s16 = _group_quant(lo, hi, lane)
    cache[base + i64(group) * i64(128) + i64(lane)] = fx.Int8(q0)
    cache[base + i64(group) * i64(128) + i64(lane) + i64(64)] = fx.Int8(q1)
    writer = scf.IfOp((lane == fx.Int32(0)).ir_value())
    with ir.InsertionPoint(writer.then_block):
        at = (base + i64(head_dim) + i64(group) * i64(2)) // i64(2)
        cache16[at] = fx.Float16(s16)
        scf.YieldOp([])


@cache
def _kernel(head_dim):
    groups = head_dim // 128

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def write(
        cache: fx.Pointer,
        cache16: fx.Pointer,
        key: fx.Pointer,
        value: fx.Pointer,
        slots: fx.Pointer,
        head_count: fx.Int32,
        block_size: fx.Int32,
        half: fx.Int32,
        stride_key_tok: fx.Int64,
        stride_key_head: fx.Int64,
        stride_val_tok: fx.Int64,
        stride_val_head: fx.Int64,
    ):
        tok = fx.Int32(fx.gpu.block_id("x"))
        head = fx.Int32(fx.gpu.block_id("y"))
        group = fx.Int32(fx.gpu.block_id("z"))
        slot = fx.Int64(slots[tok])
        live = scf.IfOp((slot >= fx.Int64(0)).ir_value())
        with ir.InsertionPoint(live.then_block):
            key_fields = (head_count, block_size, stride_key_tok, stride_key_head)
            val_fields = (head_count, block_size, stride_val_tok, stride_val_head)
            _write_half(
                cache,
                cache16,
                key,
                tok,
                head,
                group,
                slot,
                key_fields,
                head_dim,
                half,
                fx.Int32(0),
            )
            _write_half(
                cache,
                cache16,
                value,
                tok,
                head,
                group,
                slot,
                val_fields,
                head_dim,
                half,
                fx.Int32(1),
            )
            scf.YieldOp([])

    @flyc.jit
    def launch(
        cache: fx.Pointer,
        cache16: fx.Pointer,
        key: fx.Pointer,
        value: fx.Pointer,
        slots: fx.Pointer,
        head_count: fx.Int32,
        block_size: fx.Int32,
        half: fx.Int32,
        stride_key_tok: fx.Int64,
        stride_key_head: fx.Int64,
        stride_val_tok: fx.Int64,
        stride_val_head: fx.Int64,
        tokens: fx.Int32,
        stream: fx.Stream,
    ):
        write(
            cache,
            cache16,
            key,
            value,
            slots,
            head_count,
            block_size,
            half,
            stride_key_tok,
            stride_key_head,
            stride_val_tok,
            stride_val_head,
        ).launch(
            grid=(tokens, head_count, groups),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch


def kv_cache_write_g128(
    key: torch.Tensor,
    value: torch.Tensor,
    cache: torch.Tensor,
    slots: torch.Tensor,
    *,
    block_size: int,
    head_dim: int = 256,
):
    """Write K/V rows into the packed int8 G128 paged cache.

    key/value: [tokens, heads, head_dim] FP16; cache: [blocks, heads,
    block_size, 2*half] int8; slots: [tokens] int64 with -1 padding.
    """
    if key.ndim != 3 or value.shape != key.shape:
        raise ValueError("expected equal [tokens, heads, head_dim] K and V")
    tokens, heads, dim = key.shape
    if dim != head_dim or dim % 128 or head_dim != 256:
        raise ValueError("expected head_dim 256 (two G128 groups)")
    if key.dtype != torch.float16 or value.dtype != torch.float16:
        raise ValueError("expected FP16 K and V")
    half = ((head_dim + (head_dim // 128) * 2 + 15) // 16) * 16
    if cache.dtype != torch.int8 or tuple(cache.shape) != (
        cache.shape[0],
        heads,
        block_size,
        2 * half,
    ):
        raise ValueError("cache layout differs from packed int8 G128 pages")
    if cache.ndim != 4 or cache.shape[1] != heads or cache.shape[2] != block_size:
        raise ValueError("cache layout differs from packed int8 G128 pages")
    slots = slots.to(torch.int64).contiguous()
    if tokens == 0:
        return
    stream = fx.Stream(torch.cuda.current_stream(key.device))
    ptrs = [
        flyc.from_c_void_p(fx.Int8, cache.data_ptr(), assumed_align=16),
        flyc.from_c_void_p(fx.Float16, cache.data_ptr(), assumed_align=2),
        flyc.from_c_void_p(fx.Float16, key.data_ptr(), assumed_align=2),
        flyc.from_c_void_p(fx.Float16, value.data_ptr(), assumed_align=2),
        flyc.from_c_void_p(fx.Int64, slots.data_ptr(), assumed_align=8),
        heads,
        block_size,
        half,
        key.stride(0),
        key.stride(1),
        value.stride(0),
        value.stride(1),
        tokens,
        stream,
    ]
    _run_compiled(_kernel(head_dim), *ptrs)
