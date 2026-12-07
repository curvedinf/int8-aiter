# SPDX-License-Identifier: Apache-2.0
"""Grouped affine-W4 x int8 GEMM for the Qwen4 experts on gfx908 (FlyDSL).

One 256-thread block per route block (64 sorted rows of one expert) and one
column tile (256 columns for gate|up, 128 for down). Each wavefront owns
sixteen rows; mfma_i32_16x16x16i8 tiles run over sixteen-column tiles and
sixteen-wide k steps. Per 128-wide k group the int32 dot is exact and the
affine correction follows the Triton kernel's expression order
(`product = dot - zx*zw; acc += (product*sx)*sw`), so the accumulation is
bit-identical. Gate|up tiles finish with the fused SwiGLU + G128 int8
quantization (GATE_OUT); down tiles write int8 codes with per-row group
scales (QUANT_OUT). Weights are read from the natural packed layout
[E, N, K/2] (low nibble = even k) and unpacked into LDS once per tile.

Operand layout (gfx908, probed): A lane l = row (l & 15), k 4*(l>>4)+byte;
B lane l = column (l & 15), same k bytes; C lane l = rows 4*(l>>4)+i of
column (l & 15).
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import numpy as np
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, rocdl, scf
from flydsl.expr.typing import T

from .tensor_shim import _run_compiled

THREADS = 256
BM = 64
KGRP = 128
ROW_WORDS = 33  # 128 bytes + 4 of pad: the sixteen operand reads of a tile hit distinct banks
A_WORDS = BM * ROW_WORDS
OFF_A = 0


def _raw(value):
    return value.ir_value() if hasattr(value, "ir_value") else value


def _f32(value):
    return fx.Float32(_raw(value))


def _bperm(value, lane):
    return fx.Float32(fx.Int32(fx.rocdl.ds_bpermute(T.i32, (lane * 4).ir_value(), _f32(value).bitcast(fx.Int32).ir_value())).bitcast(fx.Float32))


def _nearbyint(x):
    return fx.Float32(fx.math.roundeven(_raw(x)))


def _exp2(x):
    # Triton's tl.exp2 lowers to v_exp_f32(x * log2e) on gfx908; so does fx.math.exp2.
    return fx.Float32(fx.math.exp2(_raw(x)))


def _ldexp(x, n):
    return fx.Float32((x.bitcast(fx.Int32) + (n << fx.Int32(23))).bitcast(fx.Float32))


def _gated(gate, up, limit, has_limit):
    """The Triton kernel's _gated_fp16, operation for operation."""
    gate = fx.Float32(fx.Float16(gate))
    up = fx.Float32(fx.Float16(up))
    if has_limit:
        gate = fx.Float32(arith.minimumf(_raw(gate), _raw(fx.Float32(limit))))
        up = fx.Float32(arith.minimumf(_raw(fx.Float32(arith.maximumf(_raw(up), _raw(fx.Float32(-limit))))), _raw(fx.Float32(limit))))
    log2e = fx.Float32(1.4426950216293335)
    exponent = _nearbyint(-gate * log2e)
    fraction = fx.math.fma(-gate, log2e, -exponent)
    e = _ldexp(_exp2(fraction), exponent.to(fx.Int32))
    e = fx.Float32(arith.select(_raw(gate <= fx.Float32(-88.72283935546875)), fx.Float32(float("inf")).ir_value(), _raw(e)))
    e = fx.Float32(arith.select(_raw(gate > fx.Float32(103.2789306640625)), fx.Float32(0.0).ir_value(), _raw(e)))
    silu = fx.Float32(fx.Float16(gate / (fx.Float32(1.0) + e)))
    return fx.Float32(fx.Float16(silu * up))


def _fmax(a, b):
    return fx.Float32(arith.maximumf(_raw(a), _raw(b)))


def _abs(a):
    return fx.Float32(fx.math.absf(_raw(a)))


def _f16_bits(v):
    return fx.Int32(v.bitcast(fx.Int16)).to(fx.Int32) & fx.Int32(0xFFFF)


def _from_f16_bits(w):
    return fx.Float32(fx.Float16(w.to(fx.Int16).bitcast(fx.Float16)))


def _unpack8(word):
    """Eight 4-bit codes (nibble pairs k1k0 k3k2 k5k4 k7k6 in bytes 0..3) -> [k0 k1 k2 k3], [k4 k5 k6 k7]."""
    lo = word & fx.Int32(0x0F0F0F0F)
    hi = (word >> fx.Int32(4)) & fx.Int32(0x0F0F0F0F)
    d0 = (lo & fx.Int32(0x00FF)) | ((hi & fx.Int32(0x00FF)) << fx.Int32(8)) | (((lo >> fx.Int32(8)) & fx.Int32(0x00FF)) << fx.Int32(16)) | (((hi >> fx.Int32(8)) & fx.Int32(0x00FF)) << fx.Int32(24))
    d1 = ((lo >> fx.Int32(16)) & fx.Int32(0x00FF)) | (((hi >> fx.Int32(16)) & fx.Int32(0x00FF)) << fx.Int32(8)) | (((lo >> fx.Int32(24)) & fx.Int32(0x00FF)) << fx.Int32(16)) | (((hi >> fx.Int32(24)) & fx.Int32(0x00FF)) << fx.Int32(24))
    return d0, d1


def pack_natural(weight):
    """[..., N, K] int4 codes (0..15) -> [..., N, K/2] uint8, low nibble = even k."""
    w = np.asarray(weight, dtype=np.uint8)
    return torch.from_numpy((w[..., 0::2] | (w[..., 1::2] << 4)).copy())


@fx.struct
class _Smem:
    w: fx.Array[fx.Int32, 16384, 16]


def _gemm(gate_out, has_limit, fp16_out, dbg, x, xs, asum, w, ws, wz, out, ys, ysum, sorted_ids, ids, count,
          rows, n, k, topk, limit):
    i32x4 = T.vec(4, T.i32)
    perm = ir.Attribute.parse("#rocdl<mfma_perm_b none>")
    if gate_out:
        bn = 256
    else:
        bn = 128
    off_w = OFF_A + A_WORDS
    off_sx = off_w + bn * ROW_WORDS
    off_asum = off_sx + BM
    off_sw = off_asum + BM
    off_wz = off_sw + bn
    TOTAL = off_wz + bn
    assert TOTAL <= 16384, TOTAL
    groups = k // KGRP
    if gate_out:
        out_cols = n // 2
    else:
        out_cols = n
    k64 = fx.Int64(k)
    n64 = fx.Int64(n)
    wrow = n64 * (k64 // 2)
    zero = fx.Float32(0.0)

    lds = fx.SharedAllocator().allocate(_Smem).peek()
    tid = fx.Int32(fx.gpu.thread_id("x"))
    lane = tid & 63
    wave = tid >> 6
    route = fx.Int32(fx.gpu.block_id("x"))
    ctile0 = fx.Int32(fx.gpu.block_id("y"))
    c0 = ctile0 * bn
    l16 = lane & 15
    h16 = lane >> 4
    expert = fx.Int32(ids[route])
    rm = [fx.Int32(sorted_ids[route * BM + wave * 16 + 4 * h16 + i]) for i in range(4)]
    row_ok = [r < rows for r in rm]
    acc = [[zero] * 4 for _ in range(bn // 16)]

    def src_row(r):
        if gate_out:
            return r // topk
        return r

    def pick(ok, v):
        return fx.Int32(arith.select(_raw(ok), _raw(v), fx.Int32(0).ir_value()))

    def barrier():
        llvm.inline_asm(res=None, operands_=[], asm_string="s_waitcnt lgkmcnt(0)\ns_barrier", constraints="~{memory}", has_side_effects=True)

    def load_i32(ptr, ok):
        blk = scf.IfOp(_raw(ok), results_=[T.i32], has_else=True)
        with ir.InsertionPoint(blk.then_block):
            scf.YieldOp([_raw(fx.Int32(llvm.load(T.i32, ptr.llvm_ptr, alignment=4)))])
        with ir.InsertionPoint(blk.else_block):
            scf.YieldOp([fx.Int32(0).ir_value()])
        return fx.Int32(blk.results[0])

    def load_f32(ptr, ok):
        blk = scf.IfOp(_raw(ok), results_=[T.f32], has_else=True)
        with ir.InsertionPoint(blk.then_block):
            scf.YieldOp([_raw(fx.Float32(llvm.load(T.f32, ptr.llvm_ptr, alignment=4)))])
        with ir.InsertionPoint(blk.else_block):
            scf.YieldOp([fx.Float32(0.0).ir_value()])
        return fx.Float32(blk.results[0])

    def load_i32x4(ptr, ok):
        blk = scf.IfOp(_raw(ok), results_=[i32x4], has_else=True)
        with ir.InsertionPoint(blk.then_block):
            scf.YieldOp([_raw(fx.Vector(llvm.load(i32x4, ptr.llvm_ptr, alignment=16)))])
        with ir.InsertionPoint(blk.else_block):
            scf.YieldOp([_raw(fx.Vector.from_elements([fx.Int32(0)] * 4))])
        return fx.Vector(blk.results[0])

    def stage(kg):
        for i in range(BM * 8 // THREADS):
            idx = i * THREADS + tid
            r = idx >> 3
            rm_r = fx.Int32(sorted_ids[route * BM + r])
            ok_r = rm_r < rows  # padded positions carry the sentinel M
            sr = src_row(pick(ok_r, rm_r))
            src = x + (fx.Int64(sr) * k64 + kg.to(fx.Int64) * KGRP + (idx & 7).to(fx.Int64) * 16)
            dst = lds.w.ptr + OFF_A + r * ROW_WORDS + (idx & 7) * 4
            llvm.store(load_i32x4(src, ok_r), dst.llvm_ptr, alignment=16)
        for i in range(bn * 4 // THREADS):
            idx = i * THREADS + tid
            col = idx >> 2
            base = w + (fx.Int64(expert) * wrow + fx.Int64(c0 + col) * (k64 // 2) + kg.to(fx.Int64) * 64 + (idx & 3).to(fx.Int64) * 16)
            raw = fx.Vector(llvm.load(i32x4, base.llvm_ptr, alignment=16))
            dst = lds.w.ptr + off_w + col * ROW_WORDS + (idx & 3) * 8
            for j in range(4):
                d0, d1 = _unpack8(raw[j])
                (dst + 2 * j).store(d0)
                (dst + 2 * j + 1).store(d1)
        blk = scf.IfOp(_raw(tid < BM))
        with ir.InsertionPoint(blk.then_block):
            rm_r = fx.Int32(sorted_ids[route * BM + tid])
            ok = rm_r < rows
            sr0 = src_row(pick(ok, rm_r))
            aoff = fx.Int64(sr0) * fx.Int64(groups) + kg.to(fx.Int64)
            (lds.w.ptr + off_sx + tid).store(load_f32(xs + aoff, ok).bitcast(fx.Int32))
            (lds.w.ptr + off_asum + tid).store(load_i32(asum + aoff, ok))
            scf.YieldOp([])
        blk = scf.IfOp(_raw(tid < bn))
        with ir.InsertionPoint(blk.then_block):
            soff = (fx.Int64(expert) * n64 + fx.Int64(c0 + tid)) * fx.Int64(groups) + kg.to(fx.Int64)
            (lds.w.ptr + off_sw + tid).store(_f16_bits((ws + soff).load()))
            (lds.w.ptr + off_wz + tid).store(_f16_bits((wz + soff).load()))
            scf.YieldOp([])

    def compute(kg):
        sxv = [fx.Float32(fx.Int32((lds.w.ptr + off_sx + wave * 16 + 4 * h16 + i).load()).bitcast(fx.Float32)) for i in range(4)]
        zxv = [fx.Int32((lds.w.ptr + off_asum + wave * 16 + 4 * h16 + i).load()).to(fx.Float32) for i in range(4)]
        n_ct = bn // 16
        zero_i = fx.Int32(0)
        # One dynamic k-step loop per wavefront: one A read, n_ct B reads and
        # n_ct independent MFMA chains per step; dots are loop-carried.
        kloop = scf.ForOp(fx.Int32(0).ir_value(), fx.Int32(KGRP // 16).ir_value(), fx.Int32(1).ir_value(),
                          [zero_i.ir_value()] * (n_ct * 4))
        with ir.InsertionPoint(kloop.body):
            ks = fx.Int32(kloop.induction_variable)
            dargs = kloop.inner_iter_args
            dots = [[fx.Int32(dargs[ct * 4 + i]) for i in range(4)] for ct in range(n_ct)]
            a = fx.Int32((lds.w.ptr + OFF_A + (wave * 16 + l16) * ROW_WORDS + ks * 4 + h16).load())
            outs = []
            for ct in range(n_ct):
                b = fx.Int32((lds.w.ptr + off_w + (ct * 16 + l16) * ROW_WORDS + ks * 4 + h16).load())
                d = fx.Vector(rocdl.mfma_i32_16x16x16i8_(i32x4, a.ir_value(), b.ir_value(), fx.Vector.from_elements(dots[ct]).ir_value(), 0, 0, perm))
                outs.extend([d[i].ir_value() for i in range(4)])
            scf.YieldOp(outs)
        dres = kloop.results
        for ct in range(n_ct):
            dot = [fx.Int32(dres[ct * 4 + i]) for i in range(4)]
            sw = _from_f16_bits(fx.Int32((lds.w.ptr + off_sw + ct * 16 + l16).load()))
            zw = _from_f16_bits(fx.Int32((lds.w.ptr + off_wz + ct * 16 + l16).load()))
            prev = acc[ct]
            acc[ct] = [prev[i] + ((dot[i].to(fx.Float32) - zxv[i] * zw) * sxv[i]) * sw for i in range(4)]

    def reduce16(vals, is_sum):
        out_v = list(vals)
        for o in (1, 2, 4, 8):
            out_v = [(v + _bperm(v, lane ^ o)) if is_sum else _fmax(v, _bperm(v, lane ^ o)) for v in out_v]
        return out_v

    n_acc = bn // 16

    def body():
        nonlocal acc
        loop = scf.ForOp(fx.Int32(0).ir_value(), fx.Int32(groups).ir_value(), fx.Int32(1).ir_value(),
                         [_raw(acc[ct][i]) for ct in range(n_acc) for i in range(4)])
        with ir.InsertionPoint(loop.body):
            kg = fx.Int32(loop.induction_variable)
            args = loop.inner_iter_args
            acc = [[fx.Float32(args[ct * 4 + i]) for i in range(4)] for ct in range(n_acc)]
            stage(kg)
            barrier()
            compute(kg)
            barrier()
            scf.YieldOp([_raw(acc[ct][i]) for ct in range(n_acc) for i in range(4)])
        res = loop.results
        acc = [[fx.Float32(res[ct * 4 + i]) for i in range(4)] for ct in range(n_acc)]
        if dbg == 1:
            for i in range(4):
                blk = scf.IfOp(_raw(row_ok[i]))
                with ir.InsertionPoint(blk.then_block):
                    base = out + (fx.Int64(rm[i]) * n64 + (c0 + l16).to(fx.Int64))
                    for ct in range(n_acc):
                        (base + ct * 16).store(acc[ct][i])
                    scf.YieldOp([])
            return
        # Epilogue: one result row at a time; the SwiGLU is evaluated twice
        # (for the row max, then for the codes) so no activation vector stays
        # live across the reduction.
        for i in range(4):
            ok_i = row_ok[i]
            if gate_out:
                vals = [_gated(acc[ct][i], acc[ct + 8][i], limit, has_limit) for ct in range(8)]
                m = _abs(vals[0])
                for v in vals[1:]:
                    m = _fmax(m, _abs(v))
                m = reduce16([m], False)[0]
                scale = _fmax(m / fx.Float32(127.0), fx.Float32(1e-30))
                vals = [_gated(acc[ct][i], acc[ct + 8][i], limit, has_limit) for ct in range(8)]
                codes = [_nearbyint(v / scale) for v in vals]
                total = codes[0]
                for c in codes[1:]:
                    total = total + c
                total = reduce16([total], True)[0]
                base = out + (fx.Int64(rm[i]) * fx.Int64(out_cols) + (ctile0 * 128 + l16).to(fx.Int64))
                blk = scf.IfOp(_raw(ok_i))
                with ir.InsertionPoint(blk.then_block):
                    for ct in range(8):
                        (base + ct * 16).store(fx.Int8(codes[ct].to(fx.Int32)))
                    scf.YieldOp([])
                blk = scf.IfOp(_raw(ok_i & (l16 == 0)))
                with ir.InsertionPoint(blk.then_block):
                    (ys + (fx.Int64(rm[i]) * fx.Int64(out_cols // 128) + ctile0.to(fx.Int64))).store(scale)
                    (ysum + (fx.Int64(rm[i]) * fx.Int64(out_cols // 128) + ctile0.to(fx.Int64))).store(total.to(fx.Int32))
                    scf.YieldOp([])
            else:
                # Direct fp32/fp16 down output: no per-row scales (the Triton contract).
                base = out + (fx.Int64(rm[i]) * n64 + (c0 + l16).to(fx.Int64))
                blk = scf.IfOp(_raw(ok_i))
                with ir.InsertionPoint(blk.then_block):
                    for ct in range(n_acc):
                        if fp16_out:
                            (base + ct * 16).store(fx.Float16(acc[ct][i]))
                        else:
                            (base + ct * 16).store(acc[ct][i])
                    scf.YieldOp([])

    active = scf.IfOp(_raw(route * BM < fx.Int32(count[0])))
    with ir.InsertionPoint(active.then_block):
        body()
        scf.YieldOp([])


@cache
def _kernel(gate_out, has_limit, fp16_out, dbg):
    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def gemm(x: fx.Pointer, xs: fx.Pointer, asum: fx.Pointer, w: fx.Pointer, ws: fx.Pointer, wz: fx.Pointer,
             out: fx.Pointer, ys: fx.Pointer, ysum: fx.Pointer, sorted_ids: fx.Pointer, ids: fx.Pointer, count: fx.Pointer,
             rows: fx.Int32, n: fx.Int32, k: fx.Int32, topk: fx.Int32, limit: fx.Float32):
        _gemm(gate_out, has_limit, fp16_out, dbg, x, xs, asum, w, ws, wz, out, ys, ysum, sorted_ids, ids, count, rows, n, k, topk, limit)

    @flyc.jit
    def launch(x: fx.Pointer, xs: fx.Pointer, asum: fx.Pointer, w: fx.Pointer, ws: fx.Pointer, wz: fx.Pointer,
               out: fx.Pointer, ys: fx.Pointer, ysum: fx.Pointer, sorted_ids: fx.Pointer, ids: fx.Pointer, count: fx.Pointer,
               rows: fx.Int32, n: fx.Int32, k: fx.Int32, topk: fx.Int32, limit: fx.Float32, blocks: fx.Int32, ctiles: fx.Int32, stream: fx.Stream):
        gemm(x, xs, asum, w, ws, wz, out, ys, ysum, sorted_ids, ids, count, rows, n, k, topk, limit).launch(
            grid=(blocks, ctiles, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


def moe_gemm(x, xs, asum, w, ws, wz, plan, *, topk, down, limit, out, ys=None, ysum=None, dbg=False):
    """Plan = (sorted_ids, ids, count) from moe_align_block_size with tile 64.
    w: [E, N, K/2] uint8 natural nibbles; ws/wz: [E, N, K/128] fp16; out int8 [M, N or N/2];
    ys fp32 [M, groups]; ysum int32 [M, groups] (gate|up only)."""
    sorted_ids, ids, count = plan
    k = x.shape[1]
    rows = x.shape[0] * topk if not down else x.shape[0]  # output rows M = tokens*topk for gate|up
    n = w.shape[1]
    launch = _kernel(not down, limit is not None, out.dtype == torch.float16, dbg)
    if ys is None:
        ys = torch.zeros((1,), dtype=torch.float32, device=x.device)
    if ysum is None:
        ysum = torch.zeros((1,), dtype=torch.int32, device=x.device)
    if dbg:
        out_t = fx.Float32
    elif out.dtype == torch.float16:
        out_t = fx.Float16
    elif down:
        out_t = fx.Float32
    else:
        out_t = fx.Int8
    ptrs = [flyc.from_c_void_p(t_, t.data_ptr(), assumed_align=a) for t_, t, a in (
        (fx.Int8, x, 16), (fx.Float32, xs, 4), (fx.Int32, asum, 4), (fx.Uint8, w, 16), (fx.Float16, ws, 2), (fx.Float16, wz, 2),
        (out_t, out, 16), (fx.Float32, ys, 4), (fx.Int32, ysum, 4),
        (fx.Int32, sorted_ids, 4), (fx.Int32, ids, 4), (fx.Int32, count, 4))]
    _run_compiled(launch, *ptrs, rows, n, k, topk, float(limit) if limit is not None else 0.0, ids.numel(), 1 if not down else n // 128,
                  fx.Stream(torch.cuda.current_stream(x.device)))
