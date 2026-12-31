# SPDX-License-Identifier: Apache-2.0
"""Tiled and long-staged dense Q8_0 single-row projection for gfx908.

One 256-thread workgroup owns four output columns. Each thread decodes one
32-value block quarter across the four columns and streams 1024-element K
tiles directly from global memory. The per-thread tile accumulation, thread
reduction across four waves, and subgroup XOR tree reproduce the portable
Q8_0 staged/tiled/long-staged fallback bitwise.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, rocdl, scf
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.gfx908_q8_dense import _barrier, _raw
from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

THREADS = 256
SMEM_WORDS = 1024
KERNEL_NAME = "aiter_q8_tiled_gfx908"


@fx.struct
class _Smem:
    words: fx.Array[fx.Int32, SMEM_WORDS, 16]


def _ushr(a, b):
    return fx.Int32(arith.shrui(_raw(a), _raw(b)))


def _byte_f32(word, index):
    raw = _ushr(word, fx.Int32(index * 8)) & fx.Int32(0xFF)
    signed = (raw ^ fx.Int32(0x80)) - fx.Int32(0x80)
    return signed.to(fx.Float32)


def _shuffle_xor_f32(value, lane, distance):
    word = value.bitcast(fx.Int32)
    other = fx.Int32(
        rocdl.ds_bpermute(
            T.i32,
            ((lane ^ fx.Int32(distance)) * fx.Int32(4)).ir_value(),
            word.ir_value(),
        )
    )
    return other.bitcast(fx.Float32)


def _body(count, x, weight, output, K, N):
    sm = fx.SharedAllocator().allocate(_Smem).peek()
    tid = fx.Int32(fx.gpu.thread_id("x"))
    group = fx.Int32(fx.gpu.block_id("x"))
    zero = fx.Int32(0)
    one = fx.Int32(1)
    active = fx.Int32(llvm.load(T.i32, count.llvm_ptr, alignment=4))
    has_row = active > zero
    wave = tid >> fx.Int32(6)
    lane = tid & fx.Int32(63)
    group_col = group * fx.Int32(4)
    blocks = _ushr(K, fx.Int32(5))
    full_tiles = _ushr(blocks, fx.Int32(5))
    has_partial = (blocks & fx.Int32(31)) != zero
    row_bytes = blocks * fx.Int32(34)
    b0 = tid >> fx.Int32(3)
    j4 = (tid & fx.Int32(7)) * fx.Int32(4)
    b034 = b0 * fx.Int32(34)
    row_bases = []
    for r in range_constexpr(4):
        rc = group_col + fx.Int32(r)
        cc = (rc < N).select(rc, N - one)
        row_bases.append(weight + fx.Int64(cc) * fx.Int64(row_bytes))

    def emit_tile(tile, guarded):
        block_global = tile * fx.Int32(32) + b0

        def emit_valid():
            xpos = tile * fx.Int32(1024) + tid * fx.Int32(4)
            xv = fx.Vector(
                llvm.load(
                    T.vec(4, T.f32),
                    (x + fx.Int64(xpos) * fx.Int64(4)).llvm_ptr,
                    alignment=16,
                )
            )
            xf = [fx.Float32(xv[i]) for i in range_constexpr(4)]
            block_off = fx.Int64(block_global) * fx.Int64(34)
            code_off = block_off + fx.Int64(2) + fx.Int64(j4)
            qs = []
            for r in range_constexpr(4):
                row_base = row_bases[r]
                scale = fx.Float32(
                    fx.Float16(
                        llvm.load(
                            T.f16,
                            (row_base + block_off).llvm_ptr,
                            alignment=2,
                        )
                    )
                )
                word = fx.Int32(
                    llvm.load(
                        T.i32,
                        (row_base + code_off).llvm_ptr,
                        alignment=1,
                    )
                )
                wf = [_byte_f32(word, i) for i in range_constexpr(4)]
                p = wf[0] * xf[0]
                p = fx.math.fma(wf[1], xf[1], p)
                p = fx.math.fma(wf[2], xf[2], p)
                p = fx.math.fma(wf[3], xf[3], p)
                qs.append(p * scale)
            return qs

        if not guarded:
            return emit_valid()
        q_if = scf.IfOp(
            _raw(block_global < blocks),
            results_=[T.f32, T.f32, T.f32, T.f32],
            has_else=True,
        )
        with ir.InsertionPoint(q_if.then_block):
            qs = emit_valid()
            scf.YieldOp([q.ir_value() for q in qs])
        with ir.InsertionPoint(q_if.else_block):
            scf.YieldOp([fx.Float32(0.0).ir_value() for _ in range_constexpr(4)])
        return [fx.Float32(q_if.results[r]) for r in range_constexpr(4)]

    init = [fx.Float32(0.0).ir_value() for _ in range_constexpr(4)]
    loop = scf.ForOp(zero.ir_value(), full_tiles.ir_value(), one.ir_value(), init)
    with ir.InsertionPoint(loop.body):
        tile = fx.Int32(loop.induction_variable)
        accs = [fx.Float32(loop.inner_iter_args[i]) for i in range_constexpr(4)]
        qs = emit_tile(tile, False)
        scf.YieldOp([(accs[i] + qs[i]).ir_value() for i in range_constexpr(4)])
    accs = [fx.Float32(loop.results[i]) for i in range_constexpr(4)]
    part_if = scf.IfOp(
        _raw(has_partial),
        results_=[T.f32, T.f32, T.f32, T.f32],
        has_else=True,
    )
    with ir.InsertionPoint(part_if.then_block):
        qs = emit_tile(full_tiles, True)
        scf.YieldOp([(accs[i] + qs[i]).ir_value() for i in range_constexpr(4)])
    with ir.InsertionPoint(part_if.else_block):
        scf.YieldOp([acc.ir_value() for acc in accs])
    accs = [fx.Float32(part_if.results[i]) for i in range_constexpr(4)]
    for r in range_constexpr(4):
        bit = accs[r].bitcast(fx.Int32)
        llvm.store(
            bit.ir_value(),
            (sm.words.ptr + tid * fx.Int32(4) + fx.Int32(r)).llvm_ptr,
            alignment=4,
        )
    _barrier()
    row = wave & fx.Int32(3)
    a = fx.Float32(0.0)
    for j in range_constexpr(4):
        idx_t = lane + fx.Int32(j * 64)
        idx = idx_t * fx.Int32(4) + row
        bits_val = fx.Int32(
            llvm.load(T.i32, (sm.words.ptr + idx).llvm_ptr, alignment=4)
        )
        a = a + bits_val.bitcast(fx.Float32)
    total = a
    for distance in (1, 2, 4, 8, 16, 32):
        total = total + _shuffle_xor_f32(total, lane, distance)
    col = group_col + row
    ok = has_row & (col < N) & (lane == zero)
    store_if = scf.IfOp(_raw(ok))
    with ir.InsertionPoint(store_if.then_block):
        llvm.store(total.ir_value(), (output + fx.Int64(col)).llvm_ptr, alignment=4)
        scf.YieldOp([])


@cache
def tiled_kernel():
    @flyc.kernel(name=KERNEL_NAME, known_block_size=[THREADS, 1, 1])
    def kernel(
        count: fx.Pointer,
        x: fx.Pointer,
        weight: fx.Pointer,
        output: fx.Pointer,
        K: fx.Int32,
        N: fx.Int32,
    ):
        _body(count, x, weight, output, K, N)

    @flyc.jit
    def launch(
        count: fx.Pointer,
        x: fx.Pointer,
        weight: fx.Pointer,
        output: fx.Pointer,
        K: fx.Int32,
        N: fx.Int32,
        groups: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(count, x, weight, output, K, N).launch(
            grid=(groups, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch


def launch_q8_tiled(count, x, weight, output, K, N, stream=None):

    import torch

    if stream is None:
        stream = fx.Stream(torch.cuda.current_stream(x.device))
    groups = (N + 3) // 4
    ptrs = [
        flyc.from_c_void_p(fx.Int32, count.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Uint8, x.data_ptr(), assumed_align=16),
        flyc.from_c_void_p(fx.Uint8, weight.data_ptr(), assumed_align=1),
        flyc.from_c_void_p(fx.Float32, output.data_ptr(), assumed_align=4),
    ]
    _run_compiled(tiled_kernel(), *ptrs, K, N, groups, stream)
