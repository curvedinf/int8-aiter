# SPDX-License-Identifier: Apache-2.0
"""Dense Q8_0 K=384 single-row projection for gfx908 (FlyDSL).

One 256-thread workgroup owns sixteen output columns. Four 16-lane rows in
each wave share one 64-lane wave, and each lane reduces one 32-value Q8_0
block of its row's column. Activations are staged once per workgroup into
padded LDS blocks. The multiply, add, scale and reduction order match the
portable Q8_0 fallback GEMV bitwise.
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
WAVES = 4
COLS_PER_WAVE = 4
COLS_PER_GROUP = WAVES * COLS_PER_WAVE
BLOCKS = 12
ROW_BYTES = 408
X_STRIDE = 36
X_WORDS = BLOCKS * X_STRIDE
KERNEL_NAME = "aiter_q8_k384_gfx908"


@fx.struct
class _Smem:
    x: fx.Array[fx.Float32, X_WORDS, 16]


def _ushr(a, b):
    return fx.Int32(arith.shrui(_raw(a), _raw(b)))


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


def _byte_f32(word, index):
    raw = _ushr(word, fx.Int32(index * 8)) & fx.Int32(0xFF)
    signed = (raw ^ fx.Int32(0x80)) - fx.Int32(0x80)
    return signed.to(fx.Float32)


def _body(count, x, weight, output, N):
    sm = fx.SharedAllocator().allocate(_Smem).peek()
    tid = fx.Int32(fx.gpu.thread_id("x"))
    group = fx.Int32(fx.gpu.block_id("x"))
    zero = fx.Int32(0)
    one = fx.Int32(1)
    active = fx.Int32(llvm.load(T.i32, count.llvm_ptr, alignment=4))
    has_row = active > zero

    stage_if = scf.IfOp(_raw(tid < fx.Int32(96)))
    with ir.InsertionPoint(stage_if.then_block):
        block = tid >> fx.Int32(3)
        chunk = tid & fx.Int32(7)
        gx = fx.Vector(
            llvm.load(
                T.vec(4, T.f32),
                (x + fx.Int64(tid * fx.Int32(16))).llvm_ptr,
                alignment=16,
            )
        )
        dst = block * fx.Int32(X_STRIDE) + chunk * fx.Int32(4)
        llvm.store(gx.ir_value(), (sm.x.ptr + dst).llvm_ptr, alignment=16)
        scf.YieldOp([])
    _barrier()

    wave = tid >> fx.Int32(6)
    lane_wave = tid & fx.Int32(63)
    row_in_wave = lane_wave >> fx.Int32(4)
    lane_row = lane_wave & fx.Int32(15)
    slot = wave * fx.Int32(COLS_PER_WAVE) + row_in_wave
    col_raw = group * fx.Int32(COLS_PER_GROUP) + slot
    col_ok = col_raw < N
    col = col_ok.select(col_raw, N - one)
    row_base = weight + fx.Int64(col) * fx.Int64(ROW_BYTES)

    b = lane_row
    active_lane = b < fx.Int32(BLOCKS)
    laneval = scf.IfOp(_raw(active_lane), results_=[T.f32], has_else=True)
    with ir.InsertionPoint(laneval.then_block):
        b_off = row_base + fx.Int64(b) * fx.Int64(34)
        scale = fx.Float32(fx.Float16(llvm.load(T.f16, b_off.llvm_ptr, alignment=2)))
        code_base = b_off + fx.Int64(2)
        w0v = fx.Vector(llvm.load(T.vec(4, T.i32), code_base.llvm_ptr, alignment=1))
        w1v = fx.Vector(
            llvm.load(
                T.vec(4, T.i32),
                (code_base + fx.Int64(16)).llvm_ptr,
                alignment=1,
            )
        )
        xb = b * fx.Int32(X_STRIDE)
        acc = fx.Float32(0.0)
        for q in range_constexpr(4):
            x0 = fx.Vector(
                llvm.load(
                    T.vec(4, T.f32),
                    (sm.x.ptr + xb + fx.Int32(q * 4)).llvm_ptr,
                    alignment=16,
                )
            )
            x1 = fx.Vector(
                llvm.load(
                    T.vec(4, T.f32),
                    (sm.x.ptr + xb + fx.Int32(16 + q * 4)).llvm_ptr,
                    alignment=16,
                )
            )
            w0 = fx.Int32(w0v[q])
            w1 = fx.Int32(w1v[q])
            for i in range_constexpr(4):
                wf0 = _byte_f32(w0, i)
                wf1 = _byte_f32(w1, i)
                xf0 = fx.Float32(x0[i])
                xf1 = fx.Float32(x1[i])
                d0 = xf0 * wf0
                d1 = xf1 * wf1
                pair = d0 + d1
                total = pair * scale
                acc = acc + total
        scf.YieldOp([acc.ir_value()])
    with ir.InsertionPoint(laneval.else_block):
        scf.YieldOp([fx.Float32(0.0).ir_value()])

    val = fx.Float32(laneval.results[0])
    for distance in (1, 2, 4, 8):
        val = val + _shuffle_xor_f32(val, lane_wave, distance)
    val = val + fx.Float32(0.0)
    val = val + fx.Float32(0.0)
    ok = has_row & col_ok & (lane_row == zero)
    store_if = scf.IfOp(_raw(ok))
    with ir.InsertionPoint(store_if.then_block):
        llvm.store(
            val.ir_value(),
            (output + fx.Int64(col_raw)).llvm_ptr,
            alignment=4,
        )
        scf.YieldOp([])


@cache
def k384_kernel():
    @flyc.kernel(name=KERNEL_NAME, known_block_size=[THREADS, 1, 1])
    def kernel(
        count: fx.Pointer,
        x: fx.Pointer,
        weight: fx.Pointer,
        output: fx.Pointer,
        N: fx.Int32,
    ):
        _body(count, x, weight, output, N)

    @flyc.jit
    def launch(
        count: fx.Pointer,
        x: fx.Pointer,
        weight: fx.Pointer,
        output: fx.Pointer,
        N: fx.Int32,
        groups: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(count, x, weight, output, N).launch(
            grid=(groups, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch


def launch_k384(count, x, weight, output, N, stream=None):
    import torch

    if stream is None:
        stream = fx.Stream(torch.cuda.current_stream(x.device))
    groups = (N + COLS_PER_GROUP - 1) // COLS_PER_GROUP
    ptrs = [
        flyc.from_c_void_p(fx.Int32, count.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Uint8, x.data_ptr(), assumed_align=16),
        flyc.from_c_void_p(fx.Uint8, weight.data_ptr(), assumed_align=1),
        flyc.from_c_void_p(fx.Float32, output.data_ptr(), assumed_align=4),
    ]
    _run_compiled(k384_kernel(), *ptrs, N, groups, stream)
