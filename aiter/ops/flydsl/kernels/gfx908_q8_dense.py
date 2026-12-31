# SPDX-License-Identifier: Apache-2.0
"""Dense Q8_0 projection for gfx908 (FlyDSL).

One 1024-thread block (sixteen waves) owns a 128-row by 128-column output
tile. The activation matrix arrives as pre-staged FP16 and is packed into
LDS; Q8_0 weight rows are decoded by 32-element blocks to FP16 with the same
FP16 scale multiply as the reference dequantizer. Four 16-row MFMA slices per
wave are accumulated over K in the reference order.

The provider passes ``splits == 1`` for a direct output write. For split K,
each split writes a contiguous tile slab to ``partial``; the reduce kernel
sums the splits in ascending split order into ``output``.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, rocdl, scf
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from .tensor_shim import _run_compiled

THREADS = 1024
TM = 128
TN = 128
ROW_WORDS = 18  # 36 f16 per row (32 live + 4 pad); bank pair stride is even
A_WORDS = TM * ROW_WORDS
B_OFF = A_WORDS
B_WORDS = TN * ROW_WORDS
BANK_WORDS = A_WORDS + B_WORDS
TOTAL_WORDS = BANK_WORDS * 2
REDUCE_THREADS = 256
PANEL = 32


def _raw(value):
    return value.ir_value() if hasattr(value, "ir_value") else value


def _val(value):
    if hasattr(value, "ir_value"):
        return value.ir_value()
    if isinstance(value, int):
        return fx.Int32(value).ir_value()
    return value


def _shr(a, b):
    return fx.Int32(arith.shrui(_val(a), _val(b)))


def _shl(a, b):
    return fx.Int32(arith.shli(_val(a), _val(b)))


def _barrier():
    llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string="s_waitcnt lgkmcnt(0)\ns_barrier",
        constraints="~{memory}",
        has_side_effects=True,
    )


def _pk_add_f16(a, b):
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [_raw(a), _raw(b)],
            "v_pk_add_f16 $0, $1, $2",
            "=v,v,v",
        )
    )


def _pk_mul_f16(a, b):
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [_raw(a), _raw(b)],
            "v_pk_mul_f16 $0, $1, $2",
            "=v,v,v",
        )
    )


def _cvt_f16_bits(x):
    """FP32 to FP16 round-to-nearest-even, returned in the low 16 bits."""
    half = llvm.inline_asm(T.f16, [_raw(x)], "v_cvt_f16_f32 $0, $1", "=v,v")
    bits = arith.bitcast(T.i16, half)
    return fx.Int32(arith.extui(T.i32, bits))


def _decode_four(word, scale_pair):
    """Four signed Q8_0 codes in one word -> two packed FP16 result words."""
    # f16 bits 0x6400|u encode exactly 1024+u. With u = code^0x80 this is
    # 1152+code; subtracting 1152 in f16 is exact and yields the code.
    biased = word ^ fx.Int32(0x80808080)
    magic = fx.Int32(0x64646464)
    pair0 = fx.Int32(
        fx.rocdl.perm_b32(
            magic.ir_value(),
            biased.ir_value(),
            fx.Int32(0x04010400).ir_value(),
        )
    )
    pair1 = fx.Int32(
        fx.rocdl.perm_b32(
            magic.ir_value(),
            biased.ir_value(),
            fx.Int32(0x04030402).ir_value(),
        )
    )
    bias = fx.Int32(0xE480E480)
    return (
        _pk_mul_f16(_pk_add_f16(pair0, bias), scale_pair),
        _pk_mul_f16(_pk_add_f16(pair1, bias), scale_pair),
    )


@fx.struct
class _Smem:
    words: fx.Array[fx.Int32, TOTAL_WORDS, 16]


def _gemm_body(count, x, weight, dst, M, K, N, stride, splits):
    sm = fx.SharedAllocator().allocate(_Smem).peek()
    tid = fx.Int32(fx.gpu.thread_id("x"))
    lane = tid & fx.Int32(63)
    wave = _shr(tid, fx.Int32(6))
    lane_col = lane & fx.Int32(15)
    lane_group = _shr(lane, fx.Int32(4))
    gx = fx.Int32(fx.gpu.block_id("x"))
    gy = fx.Int32(fx.gpu.block_id("y"))
    gz = fx.Int32(fx.gpu.block_id("z"))
    row_start = gy * fx.Int32(TM)
    col_start = gx * fx.Int32(TN)
    zero = fx.Int32(0)
    one = fx.Int32(1)
    panel = fx.Int32(PANEL)
    last_k = K - panel

    active = fx.Int32(llvm.load(T.i32, count.llvm_ptr, alignment=4))
    valid_active = (active > zero) & (active <= M)
    run = valid_active & (row_start < active) & (col_start < N)

    run_if = scf.IfOp(_raw(run))
    with ir.InsertionPoint(run_if.then_block):
        panels = _shr(K, fx.Int32(5))
        per_split = panels // splits
        remainder = panels - per_split * splits
        bump = (remainder != zero).select(one, zero)
        chunk_panels = per_split + bump
        chunk_depth = _shl(chunk_panels, fx.Int32(5))
        depth_begin = gz * chunk_depth
        depth_end_raw = depth_begin + chunk_depth
        depth_end = depth_end_raw < K
        depth_end = depth_end.select(depth_end_raw, K)
        has_work = depth_begin < depth_end
        first_depth = has_work.select(depth_begin, last_k)

        a_row = _shr(tid, fx.Int32(3))
        a_chunk = tid & fx.Int32(7)
        b_col = _shr(tid, fx.Int32(3))
        b_sub = tid & fx.Int32(7)
        b_col_global = col_start + b_col
        b_col_safe = (b_col_global < N).select(b_col_global, zero)
        weight_row = fx.Int64(b_col_safe) * fx.Int64(stride)

        def load_a(depth):
            row_global = row_start + a_row
            row_safe = (row_global < M).select(row_global, zero)
            element = fx.Int64(row_safe) * fx.Int64(K) + fx.Int64(
                depth + a_chunk * fx.Int32(4)
            )
            raw = llvm.load(
                T.vec(4, T.f16),
                (x + element * fx.Int64(2)).llvm_ptr,
                alignment=8,
            )
            packed = fx.Vector(raw).bitcast(fx.Int32)
            return fx.Int32(packed[0]), fx.Int32(packed[1])

        def load_b(depth):
            block = _shr(depth, fx.Int32(5))
            byte_at = weight_row + fx.Int64(block) * fx.Int64(34)
            scale16 = llvm.load(T.i16, (weight + byte_at).llvm_ptr, alignment=2)
            scale = fx.Int32(arith.extui(T.i32, scale16))
            payload = byte_at + fx.Int64(2 + b_sub * fx.Int32(4))
            word = fx.Int32(llvm.load(T.i32, (weight + payload).llvm_ptr, alignment=1))
            return scale, word

        def store_a(w0, w1, bank):
            at = (
                bank * fx.Int32(BANK_WORDS)
                + a_row * fx.Int32(ROW_WORDS)
                + a_chunk * fx.Int32(2)
            )
            pair = fx.Vector.from_elements([w0, w1])
            llvm.store(pair.ir_value(), (sm.words.ptr + at).llvm_ptr, alignment=8)

        def store_b(scale, word, bank):
            scale_pair = scale | _shl(scale, fx.Int32(16))
            q0, q1 = _decode_four(word, scale_pair)
            at = (
                bank * fx.Int32(BANK_WORDS)
                + fx.Int32(B_OFF)
                + b_col * fx.Int32(ROW_WORDS)
                + b_sub * fx.Int32(2)
            )
            pair = fx.Vector.from_elements([q0, q1])
            llvm.store(pair.ir_value(), (sm.words.ptr + at).llvm_ptr, alignment=8)

        zero4 = fx.Vector.from_elements([fx.Float32(0.0)] * 4)
        last_depth = depth_end - panel
        last_depth_safe = (last_depth < zero).select(zero, last_depth)
        pre_depth0 = depth_begin + panel
        pre_depth1 = (pre_depth0 < last_depth_safe).select(pre_depth0, last_depth_safe)
        first_aw0, first_aw1 = load_a(first_depth)
        first_sc, first_w0 = load_b(first_depth)
        bank_first = _shr(first_depth, fx.Int32(5)) & one
        store_a(first_aw0, first_aw1, bank_first)
        store_b(first_sc, first_w0, bank_first)
        cur_aw0, cur_aw1 = load_a(pre_depth1)
        cur_sc, cur_w0 = load_b(pre_depth1)
        _barrier()
        perm = ir.Attribute.parse("#rocdl<mfma_perm_b none>")
        init = [zero4.ir_value()] * 4 + [
            cur_aw0.ir_value(),
            cur_aw1.ir_value(),
            cur_sc.ir_value(),
            cur_w0.ir_value(),
        ]
        loop = scf.ForOp(
            depth_begin.ir_value(),
            depth_end.ir_value(),
            panel.ir_value(),
            init,
        )
        with ir.InsertionPoint(loop.body):
            depth = fx.Int32(loop.induction_variable)
            args = loop.inner_iter_args
            accs = [fx.Vector(args[s]) for s in range_constexpr(4)]
            cur_aw0 = fx.Int32(args[4])
            cur_aw1 = fx.Int32(args[5])
            cur_sc = fx.Int32(args[6])
            cur_w0 = fx.Int32(args[7])

            future_depth0 = depth + panel + panel
            future_depth = (future_depth0 < last_depth_safe).select(
                future_depth0, last_depth_safe
            )
            future_aw0, future_aw1 = load_a(future_depth)
            future_sc, future_w0 = load_b(future_depth)

            bank = _shr(depth, fx.Int32(5)) & one
            row_wave = _shr(wave, fx.Int32(2))
            col_wave = wave & fx.Int32(3)
            row_base = row_wave * fx.Int32(32)
            col_base = col_wave * fx.Int32(32)
            for kh in range_constexpr(2):
                k_off = fx.Int32(kh * 8) + lane_group * fx.Int32(2)
                b0_word = (
                    bank * fx.Int32(BANK_WORDS)
                    + fx.Int32(B_OFF)
                    + (col_base + lane_col) * fx.Int32(ROW_WORDS)
                    + k_off
                )
                b1_word = b0_word + fx.Int32(16 * ROW_WORDS)
                a0_word = (
                    bank * fx.Int32(BANK_WORDS)
                    + (row_base + lane_col) * fx.Int32(ROW_WORDS)
                    + k_off
                )
                a1_word = a0_word + fx.Int32(16 * ROW_WORDS)
                b0 = fx.Vector(
                    llvm.load(
                        T.vec(4, T.f16),
                        (sm.words.ptr + b0_word).llvm_ptr,
                        alignment=8,
                    )
                )
                b1 = fx.Vector(
                    llvm.load(
                        T.vec(4, T.f16),
                        (sm.words.ptr + b1_word).llvm_ptr,
                        alignment=8,
                    )
                )
                a0 = fx.Vector(
                    llvm.load(
                        T.vec(4, T.f16),
                        (sm.words.ptr + a0_word).llvm_ptr,
                        alignment=8,
                    )
                )
                a1 = fx.Vector(
                    llvm.load(
                        T.vec(4, T.f16),
                        (sm.words.ptr + a1_word).llvm_ptr,
                        alignment=8,
                    )
                )
                for which, av, bv in (
                    (0, a0, b0),
                    (1, a0, b1),
                    (2, a1, b0),
                    (3, a1, b1),
                ):
                    accs[which] = fx.Vector(
                        rocdl.mfma_f32_16x16x16f16_(
                            T.vec(4, T.f32),
                            av.ir_value(),
                            bv.ir_value(),
                            accs[which].ir_value(),
                            0,
                            0,
                            perm,
                        )
                    )
            next_bank = bank ^ one
            store_a(cur_aw0, cur_aw1, next_bank)
            store_b(cur_sc, cur_w0, next_bank)
            _barrier()
            scf.YieldOp(
                [accs[s].ir_value() for s in range_constexpr(4)]
                + [
                    future_aw0.ir_value(),
                    future_aw1.ir_value(),
                    future_sc.ir_value(),
                    future_w0.ir_value(),
                ]
            )
        results = loop.results
        accs = [fx.Vector(results[s]) for s in range_constexpr(4)]

        padded_m = ((M + fx.Int32(TM - 1)) // fx.Int32(TM)) * fx.Int32(TM)
        padded_n = ((N + fx.Int32(TN - 1)) // fx.Int32(TN)) * fx.Int32(TN)
        multi = splits > one
        dst_stride = multi.select(padded_n, N)
        slab = fx.Int64(padded_m) * fx.Int64(padded_n)
        dst_base = multi.select(fx.Int64(gz) * slab, fx.Int64(0))
        row_wave = _shr(wave, fx.Int32(2))
        col_wave = wave & fx.Int32(3)
        row_base = row_wave * fx.Int32(32)
        col_base = col_wave * fx.Int32(32)
        full_tile = ((row_start + fx.Int32(TM)) <= active) & (
            (col_start + fx.Int32(TN)) <= N
        )
        full_if = scf.IfOp(_raw(full_tile), has_else=True)
        with ir.InsertionPoint(full_if.then_block):
            for rs in range_constexpr(2):
                for cs in range_constexpr(2):
                    which = rs * 2 + cs
                    col = col_start + col_base + fx.Int32(cs * 16) + lane_col
                    for i in range_constexpr(4):
                        row = (
                            row_start
                            + row_base
                            + fx.Int32(rs * 16 + lane_group * 4 + i)
                        )
                        at = (
                            dst_base
                            + fx.Int64(row) * fx.Int64(dst_stride)
                            + fx.Int64(col)
                        )
                        value = fx.Float32(accs[which][i])
                        llvm.store(value.ir_value(), (dst + at).llvm_ptr, alignment=4)
            scf.YieldOp([])
        with ir.InsertionPoint(full_if.else_block):
            for rs in range_constexpr(2):
                for cs in range_constexpr(2):
                    which = rs * 2 + cs
                    col = col_start + col_base + fx.Int32(cs * 16) + lane_col
                    col_ok = col < N
                    for i in range_constexpr(4):
                        row = (
                            row_start
                            + row_base
                            + fx.Int32(rs * 16 + lane_group * 4 + i)
                        )
                        write = (row < active) & col_ok
                        write_if = scf.IfOp(_raw(write))
                        with ir.InsertionPoint(write_if.then_block):
                            at = (
                                dst_base
                                + fx.Int64(row) * fx.Int64(dst_stride)
                                + fx.Int64(col)
                            )
                            value = fx.Float32(accs[which][i])
                            llvm.store(
                                value.ir_value(), (dst + at).llvm_ptr, alignment=4
                            )
                            scf.YieldOp([])
            scf.YieldOp([])
        scf.YieldOp([])


def _reduce_body(count, partial, output, M, N, splits):
    tid = fx.Int32(fx.gpu.thread_id("x"))
    gx = fx.Int32(fx.gpu.block_id("x"))
    row = fx.Int32(fx.gpu.block_id("y"))
    zero = fx.Int32(0)
    one = fx.Int32(1)
    active = fx.Int32(llvm.load(T.i32, count.llvm_ptr, alignment=4))
    valid_active = (active > zero) & (active <= M)
    col = (gx * fx.Int32(REDUCE_THREADS) + tid) * fx.Int32(4)
    inside = valid_active & (row < active) & (col < N)
    col_if = scf.IfOp(_raw(inside))
    with ir.InsertionPoint(col_if.then_block):
        padded_m = ((M + fx.Int32(TM - 1)) // fx.Int32(TM)) * fx.Int32(TM)
        padded_n = ((N + fx.Int32(TN - 1)) // fx.Int32(TN)) * fx.Int32(TN)
        slab = fx.Int64(padded_m) * fx.Int64(padded_n)
        base = fx.Int64(row) * fx.Int64(padded_n) + fx.Int64(col)
        zero4 = fx.Vector.from_elements([fx.Float32(0.0)] * 4)
        init = [zero4.ir_value()]
        loop = scf.ForOp(zero.ir_value(), splits.ir_value(), one.ir_value(), init)
        with ir.InsertionPoint(loop.body):
            split = fx.Int32(loop.induction_variable)
            acc = fx.Vector(loop.inner_iter_args[0])
            at = fx.Int64(split) * slab + base
            value = fx.Vector(
                llvm.load(T.vec(4, T.f32), (partial + at).llvm_ptr, alignment=16)
            )
            total = acc + value
            scf.YieldOp([total.ir_value()])
        result = fx.Vector(loop.results[0])
        out_at = fx.Int64(row) * fx.Int64(N) + fx.Int64(col)
        llvm.store(result.ir_value(), (output + out_at).llvm_ptr, alignment=16)
        scf.YieldOp([])


@cache
def _gemm_kernel():
    @flyc.kernel(
        name="aiter_q8_gemm_gfx908",
        known_block_size=[THREADS, 1, 1],
    )
    def kernel(
        count: fx.Pointer,
        x: fx.Pointer,
        weight: fx.Pointer,
        dst: fx.Pointer,
        M: fx.Int32,
        K: fx.Int32,
        N: fx.Int32,
        stride: fx.Int32,
        splits: fx.Int32,
    ):
        _gemm_body(count, x, weight, dst, M, K, N, stride, splits)

    @flyc.jit
    def launch(
        count: fx.Pointer,
        x: fx.Pointer,
        weight: fx.Pointer,
        dst: fx.Pointer,
        M: fx.Int32,
        K: fx.Int32,
        N: fx.Int32,
        stride: fx.Int32,
        splits: fx.Int32,
        columns: fx.Int32,
        rows: fx.Int32,
        split_count: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(count, x, weight, dst, M, K, N, stride, splits).launch(
            grid=(columns, rows, split_count),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch


@cache
def _reduce_kernel():
    @flyc.kernel(
        name="aiter_q8_reduce_gfx908",
        known_block_size=[REDUCE_THREADS, 1, 1],
    )
    def kernel(
        count: fx.Pointer,
        partial: fx.Pointer,
        output: fx.Pointer,
        M: fx.Int32,
        N: fx.Int32,
        splits: fx.Int32,
    ):
        _reduce_body(count, partial, output, M, N, splits)

    @flyc.jit
    def launch(
        count: fx.Pointer,
        partial: fx.Pointer,
        output: fx.Pointer,
        M: fx.Int32,
        N: fx.Int32,
        splits: fx.Int32,
        column_blocks: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(count, partial, output, M, N, splits).launch(
            grid=(column_blocks, M, 1),
            block=(REDUCE_THREADS, 1, 1),
            stream=stream,
        )

    return launch


def launch_q8_gemm(
    count,
    x,
    weight,
    dst,
    *,
    M,
    K,
    N,
    stride,
    splits,
    columns,
    rows,
    stream=None,
):
    """Launch the gfx908 dense Q8_0 GEMM external kernel."""
    import torch

    if stream is None:
        stream = fx.Stream(torch.cuda.current_stream(x.device))
    ptrs = [
        flyc.from_c_void_p(fx.Int32, count.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Uint8, x.data_ptr(), assumed_align=16),
        flyc.from_c_void_p(fx.Uint8, weight.data_ptr(), assumed_align=1),
        flyc.from_c_void_p(fx.Float32, dst.data_ptr(), assumed_align=4),
    ]
    _run_compiled(
        _gemm_kernel(),
        *ptrs,
        M,
        K,
        N,
        stride,
        splits,
        columns,
        rows,
        splits,
        stream,
    )


def launch_q8_reduce(
    count,
    partial,
    output,
    *,
    M,
    N,
    splits,
    groups=None,
    stream=None,
):
    """Launch the gfx908 dense Q8 split-K reduction kernel."""
    import torch

    if stream is None:
        stream = fx.Stream(torch.cuda.current_stream(output.device))
    ptrs = [
        flyc.from_c_void_p(fx.Int32, count.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Float32, partial.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Float32, output.data_ptr(), assumed_align=4),
    ]
    column_blocks = (N + REDUCE_THREADS * 4 - 1) // (REDUCE_THREADS * 4)
    _run_compiled(
        _reduce_kernel(),
        *ptrs,
        M,
        N,
        splits,
        column_blocks,
        stream,
    )
