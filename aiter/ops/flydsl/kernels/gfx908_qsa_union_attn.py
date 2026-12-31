# SPDX-License-Identifier: Apache-2.0
"""QSA union sparse attention for gfx908 (FlyDSL).

One block (256 threads, four wavefronts) per group of sixteen consecutive
query rows: sixty-four Q rows (sixteen tokens x four heads, head_dim 256,
fp16) held in MFMA A-operand registers, each wavefront owning four tokens.
The planner's selected four-token blocks are processed two tiles (32 keys)
per iteration: the block dequantizes the next pair's int8 G128 K/V into LDS
as fp16 while the wavefronts run masked Q.K^T, an online softmax and P.V on
full 16x16x16 MFMA tiles. The HIP C++ kernel in int8-vllm
(benchmarks/kernels/gfx908/qsa_union_attn.cu) is the reference this port is
validated against.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, rocdl, scf
from flydsl.expr.typing import T

from .gfx908_mla_values import _wave_read
from .tensor_shim import _run_compiled

THREADS = 256
WAVES = 4
DIM = 256
KEYS = 16  # keys per tile
ROWS = 16  # query rows per group
BLOCK_TK = 4  # tokens per planner block
# LDS row strides in halves: K rows padded so the sixteen keys of a read
# spread over all 32 banks; the transposed V rows use a 40-byte stride.
K_STRIDE = 264
V_STRIDE = 20
# Every 32-dim chunk of V^T carries 96 bytes of padding so the four chunk
# groups of a wavefront write disjoint banks in a fixed word order (the
# dynamic store permutation would otherwise need a select tree per word).
V_PAD = 48
V_CHUNK = 32 * V_STRIDE + V_PAD
K_HALVES = KEYS * K_STRIDE
V_HALVES = DIM * V_STRIDE + 8 * V_PAD
P_OFF = 2 * K_HALVES + 2 * V_HALVES
TOTAL = P_OFF + WAVES * KEYS * KEYS
OFF_KT0 = 0
OFF_KT1 = K_HALVES
OFF_VT0 = 2 * K_HALVES
OFF_VT1 = 2 * K_HALVES + V_HALVES

NEG_INF = float("-inf")


@fx.struct
class _Smem:
    # One flat array: every buffer is addressed by an explicit half offset.
    w: fx.Array[fx.Float16, TOTAL, 16]


def _raw(value):
    return value.ir_value() if hasattr(value, "ir_value") else value


def _minimum(a, b):
    c = a < b
    return fx.Int32(arith.select(_raw(c), _raw(a), _raw(b)))


def _select(cond, a, b):
    return fx.Int32(arith.select(_raw(cond), _raw(a), _raw(b)))


def _fselect(cond, a, b):
    return fx.Float32(arith.select(_raw(cond), _raw(a), _raw(b)))


def _fmax(a, b):
    return fx.Float32(arith.maximumf(_raw(a), _raw(b)))


def _attn(
    mode, q, q_row_stride, q_head_stride, cache, cache_page_stride, cache_token_stride,
    page_tokens, half, pages, masks, counts, cap, out, o_row_stride, o_head_stride,
    num_rows, scale_log2,
):
    # IR types need the compile-time MLIR context.
    f16x4 = T.vec(4, T.f16)
    f32x4 = T.vec(4, T.f32)
    i32x4 = T.vec(4, T.i32)
    perm = ir.Attribute.parse("#rocdl<mfma_perm_b none>")

    def load4(pointer, offset):
        return fx.Vector(llvm.load(f16x4, (pointer + offset).llvm_ptr, alignment=8))

    def mfma(a, b, c):
        return fx.Vector(rocdl.mfma_f32_16x16x16f16_(f32x4, a, b, c, 0, 0, perm))

    lds = fx.SharedAllocator().allocate(_Smem).peek()
    tid = fx.Int32(fx.gpu.thread_id("x"))
    lane = tid & 63
    wave = tid >> 6
    group = fx.Int32(fx.gpu.block_id("x"))
    count = fx.Int32(counts[group]) & fx.Int32(0x7FFFFFFF)
    row0 = group * ROWS
    lrow = lane & 15  # A-operand row: token (lrow >> 2), head (lrow & 3)
    token = row0 + wave * 4 + (lrow >> 2)
    head = lrow & 3
    l16 = lane & 15
    h16 = lane >> 4
    tiles = (count + (KEYS // BLOCK_TK) - 1) // (KEYS // BLOCK_TK)
    zero = fx.Float32(0.0)
    zero4 = fx.Vector.from_elements([zero] * 4)
    zero4h = fx.Vector.from_elements([fx.Float16(0.0)] * 4)
    neg_inf = fx.Float32(NEG_INF)
    neg_inf4 = fx.Vector.from_elements([neg_inf] * 4)

    # Q in MFMA A-operand layout: lane l holds row (l & 15), dims
    # k * 16 + (l >> 4) * 4 .. +3.
    qbase = q + fx.Int64(token) * q_row_stride + fx.Int64(head) * q_head_stride
    qoff = [k * 16 + h16 * 4 for k in range(DIM // 16)]
    qload = scf.IfOp((token < num_rows).ir_value(), results_=[f16x4] * (DIM // 16), has_else=True)
    with ir.InsertionPoint(qload.then_block):
        scf.YieldOp([_raw(load4(qbase, o)) for o in qoff])
    with ir.InsertionPoint(qload.else_block):
        scf.YieldOp([_raw(zero4h)] * (DIM // 16))
    qa = [fx.Vector(r) for r in qload.results]

    # Staging split: threads 0-127 dequantize K, 128-255 V; each thread
    # takes 32 consecutive dims of one of the sixteen keys. K is stored
    # [key][dim], V transposed [dim][key] because P.V contracts over keys.
    is_v = tid >= 128
    skey = _select(is_v, tid & 15, (tid & 127) >> 3)
    sdims = _select(is_v, (tid >> 4) & 7, tid & 7) << 5
    soff = sdims >> 7  # scale index: 128-channel group
    sgroup = skey >> 2

    def fetch_slot(slot):
        page = slot // page_tokens
        tok = slot - page * page_tokens + (skey & 3)
        base = (
            cache
            + fx.Int64(page) * cache_page_stride
            + fx.Int64(tok) * cache_token_stride
            + fx.Int64(_select(is_v, half, fx.Int32(0)))
        )
        raw0 = fx.Vector(llvm.load(i32x4, (base + fx.Int64(sdims)).llvm_ptr, alignment=16))
        raw1 = fx.Vector(llvm.load(i32x4, (base + fx.Int64(sdims + 16)).llvm_ptr, alignment=16))
        scale = fx.Float32(
            fx.Float16(llvm.load(T.f16, (base + fx.Int64(DIM + soff * 2)).llvm_ptr, alignment=2))
        )
        return raw0, raw1, scale

    def fetch(t):
        idx = t * (KEYS // BLOCK_TK) + sgroup
        slot = fx.Int32(pages[group * cap + _minimum(idx, count - 1)])
        return fetch_slot(slot)

    def ubyte_f32(word, b):
        return fx.Float32(llvm.inline_asm(T.f32, [_raw(word)], f"v_cvt_f32_ubyte{b} $0, $1", "=v,v"))

    def dequant4(word, scale, bias):
        word = word.bitcast(fx.Uint32) ^ fx.Uint32(0x80808080)
        return fx.Vector.from_elements(
            [fx.Float16(fx.math.fma(ubyte_f32(word, b), scale, bias)) for b in range(4)]
        )

    def stage(buf, raw0, raw1, scale):
        if mode & 4:
            return
        bias = scale * fx.Float32(-128.0)
        words = [raw0[i] for i in range(4)] + [raw1[i] for i in range(4)]
        kbase = lds.w.ptr + (OFF_KT1 if buf else OFF_KT0) + skey * K_STRIDE + sdims
        vbase = lds.w.ptr + (OFF_VT1 if buf else OFF_VT0) + fx.Int32(sdims >> 5) * V_CHUNK + skey
        split = scf.IfOp(_raw(is_v), has_else=True)
        with ir.InsertionPoint(split.then_block):
            for c in range(8):  # V: four dims per word
                v = dequant4(words[c], scale, bias)
                dst = vbase + c * 4 * V_STRIDE
                for i in range(4):
                    (dst + i * V_STRIDE).store(v[i])
            scf.YieldOp([])
        with ir.InsertionPoint(split.else_block):
            for c in range(4):  # K: 16 dims per 16-byte store
                va = dequant4(words[c * 2], scale, bias)
                vb = dequant4(words[c * 2 + 1], scale, bias)
                llvm.store(va.shuffle(vb, list(range(8))), (kbase + c * 8).llvm_ptr, alignment=16)
            scf.YieldOp([])

    def tile_scores(kt):
        if mode & 1:
            return zero4
        s8 = [zero4] * 8
        for c in range(8):
            kb = load4(lds.w.ptr, kt + l16 * K_STRIDE + c * 16 + h16 * 4)
            s8[c] = mfma(qa[c], kb, s8[c])
        for c in range(8):
            kb = load4(lds.w.ptr, kt + l16 * K_STRIDE + (c + 8) * 16 + h16 * 4)
            s8[c] = mfma(qa[c + 8], kb, s8[c])
        s = s8[0]
        for c in range(1, 8):
            s = s + s8[c]
        return s

    def apply_mask(s, mword, ok):
        valid = (mword & bit) != 0
        if ok is not True:
            valid = valid & ok
        return fx.Vector.from_elements(
            [_fselect(valid, s[i] * scale_log2, neg_inf) for i in range(4)]
        )

    def butterfly16(values, is_sum):
        for o in (1, 2, 4, 8):
            values = [
                (v + _wave_read(v, lane ^ o)) if is_sum else _fmax(v, _wave_read(v, lane ^ o))
                for v in values
            ]
        return values

    # Softmax update over one or two score sets; rescales acc in place.
    def softmax_update(a, b, has_b, m, l, acc):
        rmax = [_fmax(a[i], b[i]) if has_b else a[i] for i in range(4)]
        if not mode & 8:
            rmax = butterfly16(rmax, False)
        alpha = []
        for i in range(4):
            mn = _fmax(m[i], rmax[i])
            alpha.append(_fselect(m[i] == neg_inf, zero, fx.math.exp2(m[i] - mn)))
            m[i] = mn
        pA = [_fselect(a[i] == neg_inf, zero, fx.math.exp2(a[i] - m[i])) for i in range(4)]
        pB = [
            (
                _fselect(b[i] != neg_inf, fx.math.exp2(b[i] - m[i]), zero)
                if has_b
                else zero
            )
            for i in range(4)
        ]
        psum = [pA[i] + pB[i] for i in range(4)]
        if not mode & 8:
            psum = butterfly16(psum, True)
        for i in range(4):
            l[i] = fx.math.fma(l[i], alpha[i], psum[i])
        for d in range(DIM // 16):
            acc[d] = fx.Vector.from_elements([acc[d][j] * alpha[j] for j in range(4)])
        return pA, pB

    # V^T row (halves) of every dim tile read by P.V: sixteen consecutive
    # dims sit in one 32-dim chunk, so the chunk pad is (d >> 1) * V_PAD.
    vrow = [(d * 16 + l16) * V_STRIDE + (d >> 1) * V_PAD + h16 * 4 for d in range(DIM // 16)]

    def pv(vt, p, acc):
        if mode & 2:
            return
        # Stage P through LDS as the A operand, then P.V over V^T.
        pbase = P_OFF + wave * KEYS * KEYS
        if mode & 32:
            pa = fx.Vector.from_elements([fx.Float16(p[i]) for i in range(4)])
        else:
            for i in range(4):
                (lds.w.ptr + pbase + h16 * 4 * KEYS + l16 + i * KEYS).store(fx.Float16(p[i]))
            llvm.inline_asm(res=None, operands_=[], asm_string="s_waitcnt lgkmcnt(0)", constraints="~{memory}", has_side_effects=True)
            pa = load4(lds.w.ptr, pbase + l16 * KEYS + h16 * 4)
        vb = [load4(lds.w.ptr, vt + vrow[d]) for d in range(3)]
        for d in range(DIM // 16):
            acc[d] = mfma(pa, vb[d % 3], acc[d])
            if d + 3 < DIM // 16:
                vb[d % 3] = load4(lds.w.ptr, vt + vrow[d + 3])

    entry_lane = (lane & 15) >> 2  # planner entry this lane's key belongs to
    qi = wave * 4 + h16  # query index of this lane's four rows
    bit = fx.Int32(arith.shli(fx.Int32(1).ir_value(), ((qi & 7) << 2 | (lane & 3)).ir_value()))
    pbase_g = group * cap
    mbase_g = group * 2 * cap + (qi >> 3) * cap

    # First pair into the two K/V buffers.
    init = scf.IfOp((count > 0).ir_value())
    with ir.InsertionPoint(init.then_block):
        r0, r1, s0 = fetch(fx.Int32(0))
        stage(0, r0, r1, s0)
        second = scf.IfOp((tiles > 1).ir_value())
        with ir.InsertionPoint(second.then_block):
            r0, r1, s1 = fetch(fx.Int32(1))
            stage(1, r0, r1, s1)
            scf.YieldOp([])
        scf.YieldOp([])
    fx.gpu.barrier()

    acc0 = [zero4] * (DIM // 16)
    m0 = [neg_inf] * 4
    l0 = [zero] * 4
    n_acc = DIM // 16
    loop = scf.ForOp(
        fx.Int32(0).ir_value(),
        fx.Int32(tiles // 2).ir_value(),
        fx.Int32(1).ir_value(),
        [_raw(v) for v in acc0] + [v.ir_value() for v in m0] + [v.ir_value() for v in l0],
    )
    with ir.InsertionPoint(loop.body):
        t = fx.Int32(loop.induction_variable) * 2
        args = loop.inner_iter_args
        acc = [fx.Vector(args[d]) for d in range(n_acc)]
        m = [fx.Float32(args[n_acc + i]) for i in range(4)]
        l = [fx.Float32(args[n_acc + 4 + i]) for i in range(4)]

        iA = _minimum(t * (KEYS // BLOCK_TK) + entry_lane, count - 1)
        iB = _minimum((t + 1) * (KEYS // BLOCK_TK) + entry_lane, count - 1)
        iA2 = _minimum((t + 2) * (KEYS // BLOCK_TK) + sgroup, count - 1)
        iB2 = _minimum((t + 3) * (KEYS // BLOCK_TK) + sgroup, count - 1)
        # Mask words and the next pair's entries are issued before the
        # MFMA work so their latency overlaps the score computation.
        mwA = fx.Int32((masks + mbase_g + iA).load())
        mwB = fx.Int32((masks + mbase_g + iB).load())
        entA = fx.Int32((pages + pbase_g + iA2).load())
        entB = fx.Int32((pages + pbase_g + iB2).load())
        okA = t * (KEYS // BLOCK_TK) + entry_lane < count
        okB = (t + 1) * (KEYS // BLOCK_TK) + entry_lane < count

        sa_m = apply_mask(tile_scores(OFF_KT0), mwA, okA)
        sb_m = apply_mask(tile_scores(OFF_KT1), mwB, okB)
        pA, pB = softmax_update(sa_m, sb_m, True, m, l, acc)
        pv(OFF_VT0, pA, acc)
        pv(OFF_VT1, pB, acc)

        # Next pair's K/V: entries already in registers, single-level loads.
        def next_pair(cond, ent):
            blk = scf.IfOp(_raw(cond), results_=[i32x4, i32x4, T.f32], has_else=True)
            with ir.InsertionPoint(blk.then_block):
                n0, n1, ns = fetch_slot(ent)
                scf.YieldOp([_raw(n0), _raw(n1), _raw(ns)])
            with ir.InsertionPoint(blk.else_block):
                scf.YieldOp([_raw(fx.Vector.from_elements([fx.Int32(0)] * 4))] * 2 + [zero.ir_value()])
            return [fx.Vector(blk.results[0]), fx.Vector(blk.results[1]), fx.Float32(blk.results[2])]

        condA = t + 2 < tiles
        condB = t + 3 < tiles
        nA = next_pair(condA, entA)
        nB = next_pair(condB, entB)
        fx.gpu.barrier()
        stA = scf.IfOp(_raw(condA))
        with ir.InsertionPoint(stA.then_block):
            stage(0, nA[0], nA[1], nA[2])
            scf.YieldOp([])
        stB = scf.IfOp(_raw(condB))
        with ir.InsertionPoint(stB.then_block):
            stage(1, nB[0], nB[1], nB[2])
            scf.YieldOp([])
        fx.gpu.barrier()
        scf.YieldOp(
            [_raw(acc[d]) for d in range(n_acc)] + [m[i].ir_value() for i in range(4)] + [l[i].ir_value() for i in range(4)]
        )
    acc = [fx.Vector(loop.results[d]) for d in range(n_acc)]
    m = [fx.Float32(loop.results[n_acc + i]) for i in range(4)]
    l = [fx.Float32(loop.results[n_acc + 4 + i]) for i in range(4)]

    # A trailing even tile was staged into the first buffers.
    trailing = scf.IfOp(
        ((tiles & 1) == 1).ir_value(),
        results_=[f32x4] * n_acc + [T.f32] * 8,
        has_else=True,
    )
    with ir.InsertionPoint(trailing.then_block):
        acc_t = list(acc)
        m_t = list(m)
        l_t = list(l)
        tl = (tiles - 1) * (KEYS // BLOCK_TK) + entry_lane
        mw = _select(tl < count, fx.Int32((masks + mbase_g + _minimum(tl, cap - 1)).load()), fx.Int32(0))
        sa_m = apply_mask(tile_scores(OFF_KT0), mw, True)
        pA, _ = softmax_update(sa_m, sa_m, False, m_t, l_t, acc_t)
        pv(OFF_VT0, pA, acc_t)
        scf.YieldOp([_raw(v) for v in acc_t] + [v.ir_value() for v in m_t] + [v.ir_value() for v in l_t])
    with ir.InsertionPoint(trailing.else_block):
        scf.YieldOp([_raw(v) for v in acc] + [v.ir_value() for v in m] + [v.ir_value() for v in l])
    acc = [fx.Vector(trailing.results[d]) for d in range(n_acc)]
    m = [fx.Float32(trailing.results[n_acc + i]) for i in range(4)]
    l = [fx.Float32(trailing.results[n_acc + 4 + i]) for i in range(4)]

    # C element i of lane l is local row 4*(l >> 4) + i (token 4*wave + l >> 4,
    # head i) at dim 16*d + (l & 15).
    otoken = row0 + wave * 4 + h16
    store = scf.IfOp((otoken < num_rows).ir_value())
    with ir.InsertionPoint(store.then_block):
        obase = out + fx.Int64(otoken) * o_row_stride
        for i in range(4):
            orow = obase + fx.Int64(i) * o_head_stride + l16
            denom = _fmax(l[i], fx.Float32(1e-20))
            keep = _fselect(l[i] > zero, fx.Float32(1.0), zero)
            for d in range(DIM // 16):
                (orow + d * 16).store(fx.Float16(acc[d][i] / denom * keep))
        scf.YieldOp([])


@cache
def _kernel(mode=0):
    @flyc.kernel(
        name="aiter_qsa_union_attn_gfx908",
        known_block_size=[THREADS, 1, 1],
    )
    def attn(
        q: fx.Pointer,
        q_row_stride: fx.Int64,
        q_head_stride: fx.Int64,
        cache: fx.Pointer,
        cache_page_stride: fx.Int64,
        cache_token_stride: fx.Int64,
        page_tokens: fx.Int32,
        half: fx.Int32,
        pages: fx.Pointer,
        masks: fx.Pointer,
        counts: fx.Pointer,
        cap: fx.Int32,
        out: fx.Pointer,
        o_row_stride: fx.Int64,
        o_head_stride: fx.Int64,
        num_rows: fx.Int32,
        scale_log2: fx.Float32,
    ):
        _attn(
            mode, q, q_row_stride, q_head_stride, cache, cache_page_stride, cache_token_stride,
            page_tokens, half, pages, masks, counts, cap, out, o_row_stride, o_head_stride,
            num_rows, scale_log2,
        )

    @flyc.jit
    def launch(
        q: fx.Pointer,
        q_row_stride: fx.Int64,
        q_head_stride: fx.Int64,
        cache: fx.Pointer,
        cache_page_stride: fx.Int64,
        cache_token_stride: fx.Int64,
        page_tokens: fx.Int32,
        half: fx.Int32,
        pages: fx.Pointer,
        masks: fx.Pointer,
        counts: fx.Pointer,
        cap: fx.Int32,
        out: fx.Pointer,
        o_row_stride: fx.Int64,
        o_head_stride: fx.Int64,
        num_rows: fx.Int32,
        scale_log2: fx.Float32,
        stream: fx.Stream,
    ):
        attn(
            q, q_row_stride, q_head_stride, cache, cache_page_stride, cache_token_stride,
            page_tokens, half, pages, masks, counts, cap, out, o_row_stride, o_head_stride,
            num_rows, scale_log2,
        ).launch(grid=((num_rows + ROWS - 1) // ROWS, 1, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


def qsa_union_attn(
    q: torch.Tensor,
    cache: torch.Tensor,
    half: int,
    pages: torch.Tensor,
    masks: torch.Tensor,
    counts: torch.Tensor,
    out: torch.Tensor,
    scale_log2: float,
    mode: int = 0,
):
    """Union sparse attention over the planner output (see the module docstring).

    ``mode`` mirrors the HIP kernel's bench_mode for ablation: 1 skip Q.K,
    2 skip P.V, 4 skip K/V staging, 8 skip the softmax butterfly, 32 skip the
    P round trip through LDS.

    q, out: [rows, 4, 256] fp16; cache: [num_pages, 1, page_tokens, 2*half]
    int8 (per-token K | Ks | V | Vs, G128 scales as fp16); pages [groups, cap],
    masks [groups, 2, cap], counts [groups] int32 from the planner.
    """
    rows = q.shape[0]
    if q.dtype != torch.float16 or out.dtype != torch.float16 or cache.dtype != torch.int8:
        raise ValueError("expected fp16 q/out and int8 cache")
    cap = pages.shape[1]
    ptrs = [
        flyc.from_c_void_p(fx.Float16, q.data_ptr(), assumed_align=8),
        q.stride(0),
        q.stride(1),
        flyc.from_c_void_p(fx.Int8, cache.data_ptr(), assumed_align=16),
        cache.stride(0),
        cache.stride(2),
        cache.shape[2],
        half,
        flyc.from_c_void_p(fx.Int32, pages.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Int32, masks.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Int32, counts.data_ptr(), assumed_align=4),
        cap,
        flyc.from_c_void_p(fx.Float16, out.data_ptr(), assumed_align=8),
        out.stride(0),
        out.stride(1),
        rows,
        scale_log2,
        fx.Stream(torch.cuda.current_stream(q.device)),
    ]
    _run_compiled(_kernel(mode), *ptrs)
