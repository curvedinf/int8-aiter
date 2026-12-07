# SPDX-License-Identifier: Apache-2.0
"""Fused small-M expert block for the HY4 W4A8 experts on gfx908 (FlyDSL).

decode-shaped batches: one 256-thread block per (token, route) pair streams
one expert's gate|up columns (eight signed dot4 per 128-wide group; the int32
group dot is exact, then the Triton affine order `(dot - zx*zw) * sx * sw`),
does the SwiGLU and its G128 int8 quantization through LDS, then the down
projection, and writes the fp16 route value the route combine consumes. The
whole block is one launch instead of the routed GEMM pair's ~ten, and every
number is bit-identical to the Triton path (gate|up codes and scales, fp16
route values). Weights are read in the vector-packed layout of
pack_affine_weights(vector=True): the packed byte for column n and k-byte kb
sits at ((nt*16 + kg)*4 + b)*256 + ni*16 + a*2 + wb, with nt = n // 16,
ni = n % 16, kg = kb // 64, a = (kb % 64) // 8, b = (kb % 8) // 2; scales
at (nt*16 + kg)*16 + ni.

Measured, not wired into serving: bit-exact from 16 to 1024 tokens, but
weight-traffic-bound -- every pair streams its expert's full 384 KB -- so
under a CUDA graph it is slower than the Triton GEMM pair it replaces
(tokens=16: 181 vs 127 us; 128: 1163 vs 322 us, idle card). Kept as the
bit-exact reference and for the dot4 / nibble-unpack / SwiGLU-quant pieces.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, rocdl, scf
from flydsl.expr.typing import T

from .tensor_shim import _run_compiled

THREADS = 256
OFF_X = 0  # 512 words: the token's int8 activations
OFF_ACC = 512  # 256 fp32: gate|up accumulators / activations
OFF_Q = 768  # 128 fp32: |activation| for the group max
OFF_CODES = 896  # 128 int8 (32 words)
OFF_SC = 928  # scale_h (fp32 bits), sums_h (int32)
OFF_RED = 936  # two wavefront maxes, two wavefront sums (fp32 bits)
TOTAL = 944


def _raw(value):
    return value.ir_value() if hasattr(value, "ir_value") else value


def _f32(v):
    return fx.Float32(_raw(v))


def _fmax(a, b):
    return fx.Float32(arith.maximumf(_raw(a), _raw(b)))


def _abs(a):
    return fx.Float32(fx.math.absf(_raw(a)))


def _nearbyint(x):
    return fx.Float32(fx.math.roundeven(_raw(x)))


def _exp2(x):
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


def _sub_rn(a, b):
    """a - b as an opaque op: the backend cannot contract it into an FMA with the
    preceding multiply, matching the Triton kernel's enable_fp_fusion=False."""
    return fx.Float32(llvm.inline_asm(T.f32, [_raw(a), _raw(b)], "v_sub_f32 $0, $1, $2", "=v,v,v"))


def _to_f16_rn(x):
    """fp32 -> fp16 with v_cvt_f16_f32 (round to nearest even): the tracer's
    Float32 -> Float16 conversion lowered to a round-toward-zero pack here, and
    the Triton reference rounds ties to even (14 of 262k route values)."""
    return llvm.inline_asm(T.f16, [_raw(x)], "v_cvt_f16_f32 $0, $1", "=v,v")


def _dot4(a, b, c):
    return fx.Int32(llvm.inline_asm(T.i32, [_raw(a), _raw(b), _raw(c)], "v_dot4_i32_i8 $0, $1, $2, $3", "=v,v,v,v"))


def _nibbles(word):
    """Sixteen-bit word (nibbles k, k+1, k+2, k+3) -> four int8 codes 0..15 packed in an i32."""
    lo = word & fx.Int32(0x00000F0F)
    hi = (word >> fx.Int32(4)) & fx.Int32(0x00000F0F)
    return (lo & fx.Int32(0x000000FF)) | ((hi & fx.Int32(0x000000FF)) << fx.Int32(8)) | ((lo & fx.Int32(0x0000FF00)) << fx.Int32(8)) | ((hi & fx.Int32(0x0000FF00)) << fx.Int32(16))


def _bperm_f32(value, lane):
    return fx.Float32(fx.Int32(fx.rocdl.ds_bpermute(T.i32, (lane * 4).ir_value(), value.bitcast(fx.Int32).ir_value())).bitcast(fx.Float32))


def _reduce64(vals, is_sum, lane):
    out = list(vals)
    for o in (1, 2, 4, 8, 16, 32):
        out = [(v + _bperm_f32(v, lane ^ o)) if is_sum else _fmax(v, _bperm_f32(v, lane ^ o)) for v in out]
    return out


@fx.struct
class _Smem:
    w: fx.Array[fx.Int32, 1024, 16]


def _body(topk, has_limit, k_py, k2_py, dbg, q, xs, asum, ids, w13, s13, z13, w2, s2, z2, out, start, stop, tokens, k, limit):
    i32x4 = T.vec(4, T.i32)
    i8p = fx.PointerType.get(T.i8, 2, 1)
    k64 = fx.Int64(k)
    groups = k_py // 128
    lds = fx.SharedAllocator().allocate(_Smem).peek()
    codes8 = fx.inttoptr(i8p, fx.ptrtoint(lds.w.ptr) + OFF_CODES * 4)
    tid = fx.Int32(fx.gpu.thread_id("x"))
    lane = tid & 63
    wave = tid >> 6
    pair = fx.Int32(fx.gpu.block_id("x"))
    token = pair // topk
    route = pair - token * topk
    expert = fx.Int32(ids[token * topk + route])
    local = (expert >= start) & (expert < stop)
    expert_c = fx.Int32(arith.select(_raw(local), _raw(expert), fx.Int32(0).ir_value()))
    zero = fx.Float32(0.0)

    def barrier():
        llvm.inline_asm(res=None, operands_=[], asm_string="s_waitcnt lgkmcnt(0)\ns_barrier", constraints="~{memory}", has_side_effects=True)

    def ldw(ptr):
        return fx.Int32(llvm.load(T.i32, ptr.llvm_ptr, alignment=4))

    def ldf(ptr):
        return fx.Float32(llvm.load(T.f32, ptr.llvm_ptr, alignment=4))

    def ld16(ptr):
        return fx.Vector(llvm.load(i32x4, ptr.llvm_ptr, alignment=16))

    def f16at(ptr):
        return fx.Float32(fx.Float16(llvm.load(T.f16, ptr.llvm_ptr, alignment=2)))

    # ---- this token's int8 activations into LDS (512 words, two per thread) ----
    xbase = q + fx.Int64(token) * k64
    (lds.w.ptr + OFF_X + tid).store(ldw(xbase + fx.Int64(tid * 4)))
    (lds.w.ptr + OFF_X + tid + THREADS).store(ldw(xbase + fx.Int64((tid + THREADS) * 4)))
    barrier()

    # ---- phase A: one gate|up column per thread ----------------------------------------
    c = tid
    nt = c >> 4
    ni = c & 15
    wbase13 = w13 + fx.Int64(expert_c) * (128 * k_py)
    sbase13 = s13 + fx.Int64(expert_c) * (256 * groups)
    zbase13 = z13 + fx.Int64(expert_c) * (256 * groups)
    xrow = lds.w.ptr + OFF_X
    xsoff = fx.Int64(token) * groups
    acc = zero
    chunks = [ld16(wbase13 + fx.Int64(((nt * 16 + kg) * 4 + b) * 256 + ni * 16)) for kg in range(groups) for b in range(4)]
    for kg in range(groups):
        # Four independent accumulators (one per chunk) so the LDS and unpack
        # latencies of consecutive dot4s overlap; integer sums are order-free.
        dots = [fx.Int32(0)] * 4
        for b in range(4):
            chunk = chunks[kg * 4 + b]
            for a in range(8):
                word = (chunk[a >> 1] >> ((a & 1) * 16)) & fx.Int32(0xFFFF)
                dots[b] = _dot4(ldw(xrow + kg * 32 + a * 4 + b), _nibbles(word), dots[b])
        dot = (dots[0] + dots[1]) + (dots[2] + dots[3])
        sx = ldf(xs + xsoff + kg)
        zx = ldw(asum + xsoff + kg).to(fx.Float32)
        sw = f16at(sbase13 + (nt * 16 + kg) * 16 + ni)
        zw = f16at(zbase13 + (nt * 16 + kg) * 16 + ni)
        acc = acc + _sub_rn(dot.to(fx.Float32), zx * zw) * sx * sw
    (lds.w.ptr + OFF_ACC + c).store(acc.bitcast(fx.Int32))
    if dbg == 1:
        (out + fx.Int64(pair) * 256 + c).store(acc)
        return
    barrier()

    # ---- SwiGLU + G128 quant on the gate threads (c < 128) ----------------------------
    gblk = scf.IfOp(_raw(c < 128))
    with ir.InsertionPoint(gblk.then_block):
        g = _f32(fx.Int32(ldw(lds.w.ptr + OFF_ACC + c)).bitcast(fx.Float32))
        u = _f32(fx.Int32(ldw(lds.w.ptr + OFF_ACC + c + 128)).bitcast(fx.Float32))
        act = _gated(g, u, limit, has_limit)
        (lds.w.ptr + OFF_ACC + c).store(act.bitcast(fx.Int32))
        (lds.w.ptr + OFF_Q + c).store(_abs(act).bitcast(fx.Int32))
        if dbg == 2:
            (out + fx.Int64(pair) * 128 + c).store(act)
        scf.YieldOp([])
    barrier()
    rblk = scf.IfOp(_raw(c < 128))
    with ir.InsertionPoint(rblk.then_block):
        m = _reduce64([_f32(fx.Int32(ldw(lds.w.ptr + OFF_Q + c)).bitcast(fx.Float32))], False, lane)[0]
        blk = scf.IfOp(_raw(lane == 0))
        with ir.InsertionPoint(blk.then_block):
            (lds.w.ptr + OFF_RED + wave).store(m.bitcast(fx.Int32))
            scf.YieldOp([])
        scf.YieldOp([])
    barrier()
    m_all = _fmax(_f32(fx.Int32(ldw(lds.w.ptr + OFF_RED)).bitcast(fx.Float32)), _f32(fx.Int32(ldw(lds.w.ptr + OFF_RED + 1)).bitcast(fx.Float32)))
    scale = _fmax(m_all / fx.Float32(127.0), fx.Float32(1e-30))
    qblk = scf.IfOp(_raw(c < 128))
    with ir.InsertionPoint(qblk.then_block):
        act = _f32(fx.Int32(ldw(lds.w.ptr + OFF_ACC + c)).bitcast(fx.Float32))
        code = _nearbyint(act / scale).to(fx.Int32)
        (codes8 + c).store(fx.Int8(code))
        if dbg == 3:
            (out + fx.Int64(pair) * 130 + 1 + c).store(code.to(fx.Float32))
        s = _reduce64([code.to(fx.Float32)], True, lane)[0]
        blk = scf.IfOp(_raw(lane == 0))
        with ir.InsertionPoint(blk.then_block):
            (lds.w.ptr + OFF_RED + 2 + wave).store(s.bitcast(fx.Int32))
            blk2 = scf.IfOp(_raw(c == 0))
            with ir.InsertionPoint(blk2.then_block):
                (lds.w.ptr + OFF_SC).store(scale.bitcast(fx.Int32))
                if dbg == 3:
                    (out + fx.Int64(pair) * 130).store(scale)
                scf.YieldOp([])
            scf.YieldOp([])
        scf.YieldOp([])
    barrier()
    if dbg == 3:
        return
    sums_all = _f32(fx.Int32(ldw(lds.w.ptr + OFF_RED + 2)).bitcast(fx.Float32)) + _f32(fx.Int32(ldw(lds.w.ptr + OFF_RED + 3)).bitcast(fx.Float32))
    sums_h = sums_all.to(fx.Int32)
    scale_h = _f32(fx.Int32(ldw(lds.w.ptr + OFF_SC)).bitcast(fx.Float32))

    # ---- phase B: eight output dims per thread (dims tid, 256+tid, ...) ---------------
    wbase2 = w2 + fx.Int64(expert_c) * (2048 * (k2_py // 2))  # K of the down projection = the intermediate width
    sbase2 = s2 + fx.Int64(expert_c) * 2048
    zbase2 = z2 + fx.Int64(expert_c) * 2048
    obase = out + fx.Int64(pair) * 2048
    for j in range(8):
        d = j * THREADS + tid
        nt2 = d >> 4
        ni2 = d & 15
        dot = fx.Int32(0)
        for b in range(4):
            chunk = ld16(wbase2 + fx.Int64((nt2 * 4 + b) * 256 + ni2 * 16))
            for a in range(8):
                word = (chunk[a >> 1] >> ((a & 1) * 16)) & fx.Int32(0xFFFF)
                dot = _dot4(ldw(lds.w.ptr + OFF_CODES + a * 4 + b), _nibbles(word), dot)
        sw2 = f16at(sbase2 + d)
        zw2 = f16at(zbase2 + d)
        val = _sub_rn(dot.to(fx.Float32), sums_h.to(fx.Float32) * zw2) * scale_h * sw2
        val = fx.Float32(arith.select(_raw(local), _raw(val), fx.Float32(0.0).ir_value()))
        if dbg == 4:
            (out + fx.Int64(pair) * 2048 + d).store(val)
        else:
            llvm.store(_to_f16_rn(val), (obase + d).llvm_ptr, alignment=2)


@cache
def _kernel(topk, has_limit, k_py, k2_py, dbg):
    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def smallm(q: fx.Pointer, xs: fx.Pointer, asum: fx.Pointer, ids: fx.Pointer, w13: fx.Pointer, s13: fx.Pointer, z13: fx.Pointer,
               w2: fx.Pointer, s2: fx.Pointer, z2: fx.Pointer, out: fx.Pointer, start: fx.Int32, stop: fx.Int32, tokens: fx.Int32,
               k: fx.Int32, limit: fx.Float32):
        _body(topk, has_limit, k_py, k2_py, dbg, q, xs, asum, ids, w13, s13, z13, w2, s2, z2, out, start, stop, tokens, k, limit)

    @flyc.jit
    def launch(q: fx.Pointer, xs: fx.Pointer, asum: fx.Pointer, ids: fx.Pointer, w13: fx.Pointer, s13: fx.Pointer, z13: fx.Pointer,
               w2: fx.Pointer, s2: fx.Pointer, z2: fx.Pointer, out: fx.Pointer, start: fx.Int32, stop: fx.Int32, tokens: fx.Int32,
               k: fx.Int32, limit: fx.Float32, stream: fx.Stream):
        smallm(q, xs, asum, ids, w13, s13, z13, w2, s2, z2, out, start, stop, tokens, k, limit).launch(
            grid=(tokens * topk, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


def moe_smallm(x8, xs, asum, topk_ids, w13, s13, z13, w2, s2, z2, *, start=0, stop=0, limit=None, out=None, dbg=0):
    """x8: [tokens, 2048] int8; xs fp32 / asum int32 [tokens, 16]; topk_ids int32 [tokens, topk].
    Weights in the vector-packed layout (w13 [E, 256, 1024], w2 [E, 2048, 64], scales/zeros fp16).
    Returns fp16 route values [tokens*topk, 2048] for combine_experts."""
    tokens, k = x8.shape
    topk = topk_ids.shape[1]
    experts = w13.shape[0]
    if stop <= start:
        stop = experts
    if out is None:
        out = torch.empty((tokens * topk, 256 if dbg == 1 else 130 if dbg == 3 else 2048), dtype=torch.float32 if dbg else torch.float16, device=x8.device)
    ptrs = [flyc.from_c_void_p(t_, t.data_ptr(), assumed_align=a) for t_, t, a in (
        (fx.Int8, x8, 16), (fx.Float32, xs, 4), (fx.Int32, asum, 4), (fx.Int32, topk_ids, 4),
        (fx.Uint8, w13, 16), (fx.Float16, s13, 2), (fx.Float16, z13, 2), (fx.Uint8, w2, 16), (fx.Float16, s2, 2), (fx.Float16, z2, 2),
        (fx.Float32 if dbg else fx.Float16, out, 16))]
    k2 = w2.shape[2] * 2
    _run_compiled(_kernel(topk, limit is not None, k, k2, dbg), *ptrs, start, stop, tokens, k, float(limit) if limit is not None else 0.0,
                  fx.Stream(torch.cuda.current_stream(x8.device)))
    return out
