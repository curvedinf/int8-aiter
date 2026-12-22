# SPDX-License-Identifier: Apache-2.0
"""q4_gs32_zpf16 prefill attention for gfx908 in FlyDSL.

One block (256 threads, four wavefronts) owns ``ROWS`` query rows (``RG``
row groups of sixteen a wavefront: at GQA 8, 8 tokens with one group, 16
with two) and one K/V segment of a sequence, or the whole sequence when the
caller passes no segment buffers.  Per 32-token tile the block dequantizes
the next tile's q4 K and V into LDS (``bf16(fma(code, scale, offset * scale))``,
Meta's inference arithmetic) right after this tile's Q.K^T is issued, so the
staging runs under those MFMAs (K has one buffer, free once every wavefront
has read it; V^T two).  Then each wavefront runs its rows: Q.K^T as sixteen
chained 16x16x8 BF16 MFMAs a column block, the online softmax of
``softmax_step`` (``v_exp_f32`` of the argument times log2 e, P rounded to
BF16), and P.V as four chained MFMAs a 16-dim column block, over full MFMA
tiles.  The loop edge waits for P.V (the accumulators are the loop-carried
values): that wait is the pipe's own time, and the next tile's Q.K^T is in
flight under the next staging and softmax.

The outputs are the Triton kernel's: ``out / L`` rounded to BF16, or the
three segment buffers ``reduce_segments`` combines.  The scores and the row
sums are fp32 sums in another order than the Triton kernel's, so the outputs
agree to its rounding, not bit for bit.

``mode`` bits are compile-time diagnostics: 1 skip P.V, 2 skip Q.K^T,
4 skip the K/V staging, 8 skip the softmax arithmetic.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, math as math_d, rocdl, scf
from flydsl.expr.typing import T

from .gfx908_mla_values import _wave_read
from .tensor_shim import _run_compiled

THREADS = 256
WAVES = 4
TILE = 32  # K/V tokens a tile
HEAD = 128
LOG2E = 1.4426950216293335

# LDS, one flat BF16 array addressed by explicit half offsets.
K_STRIDE = 132  # a K row: 128 values + 4 pad
V_STRIDE = int(
    __import__("os").environ.get("Q4P_VSTRIDE", "36")
)  # a V^T row (one dim): 32 tokens + pad
V_PAD = int(
    __import__("os").environ.get("Q4P_VPAD", "16")
)  # halves of pad a 32-dim chunk: the four chunk groups of a store land on disjoint banks
P_STRIDE = 34  # a P row: 32 tokens + 2 pad


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _fmax(a, b):
    # v_max_f32 alone: arith.maximumf lowers with an ordered compare and a select for NaN
    return fx.Float32(
        llvm.inline_asm(T.f32, [_raw(a), _raw(b)], "v_max_f32 $0, $1, $2", "=v,v,v")
    )


def _fexp(x):
    # exp(x) as v_exp_f32(x * log2e): two instructions, where Triton's lowering adds an
    # underflow guard (six).  Identical for arguments above -87; below it P underflows either way.
    return fx.Float32(llvm.inline_asm(T.f32, [_raw(x)], "v_exp_f32 $0, $1", "=v,v"))


def _fsel(c, a, b):
    return fx.Float32(arith.select(_raw(c), _raw(a), _raw(b)))


def _isel(c, a, b):
    return fx.Int32(arith.select(_raw(c), _raw(a), _raw(b)))


def _sel64(c, a, b):
    return fx.Int64(arith.select(_raw(c), _raw(a), _raw(b)))


def _imax(a, b):
    return fx.Int32(arith.maxsi(_raw(a), _raw(b)))


def _imin(a, b):
    return fx.Int32(arith.minsi(_raw(a), _raw(b)))


def _fma(a, b, c):
    # raw dialect ops: the fx.math wrappers insert at a stale point inside nested conditionals
    return fx.Float32(math_d.fma(_raw(a), _raw(b), _raw(c)))


def _exp2(x):
    return fx.Float32(math_d.exp2(_raw(x)))


def _exp(x):
    """Triton's ``tl.exp`` on this AMDGCN backend (see gfx908_q4_gs32_attn)."""
    x = fx.Float32(x)
    log2e = fx.Float32(LOG2E)
    low = fx.Float32(-126.0) > (x * log2e)
    a = _fma(x, log2e, _fsel(low, fx.Float32(64.0), fx.Float32(0.0)))
    e = _exp2(a)
    n = _isel(low, fx.Int32(-64), fx.Int32(0))
    return fx.Float32(
        llvm.inline_asm(T.f32, [_raw(e), _raw(n)], "v_ldexp_f32 $0, $1, $2", "=v,v,v")
    )


def _bf16(x):
    """fp32 -> bf16 rounded to nearest even (``.to(tl.bfloat16)`` on this backend)."""
    b = x.bitcast(fx.Int32)
    r = b + ((b >> fx.Int32(16)) & fx.Int32(1)) + fx.Int32(0x7FFF)
    return fx.BFloat16(
        arith.bitcast(T.bf16, arith.trunci(T.i16, (r >> fx.Int32(16)).ir_value()))
    )


def _cdiv(a, b):
    return (a + b - 1) // b


def _rows(rg):
    return 16 * WAVES * rg


def _total(rg, kdb=0):
    k_halves = TILE * K_STRIDE
    v_halves = (HEAD // 32) * (32 * V_STRIDE + V_PAD)
    return k_halves + 2 * v_halves + _rows(rg) * P_STRIDE


@fx.struct
class _Smem:
    w: fx.Array[fx.BFloat16, _total(1), 16]


@fx.struct
class _Smem2:
    w: fx.Array[fx.BFloat16, _total(2), 16]


def _attn(
    nseg,
    mode,
    qpk,
    rg,
    kdb,
    align,
    q,
    q_stride0,
    q_stride1,
    num_qheads,
    kc,
    ks,
    ko,
    vc,
    vs,
    vo,
    bt,
    cu,
    sl,
    out,
    o_stride0,
    o_stride1,
    so,
    sm,
    se,
    scale,
    kc_blk,
    kc_slot,
    kc_head,
    ks_blk,
    ks_slot,
    ks_head,
    ko_blk,
    ko_slot,
    ko_head,
    vc_blk,
    vc_slot,
    vc_head,
    vs_blk,
    vs_slot,
    vs_head,
    vo_blk,
    vo_slot,
    vo_head,
    bt_stride,
    num_seqs,
):
    rows = _rows(rg)
    block_q = rows // qpk  # tokens a block
    k_halves = TILE * K_STRIDE
    v_halves = (HEAD // 32) * (32 * V_STRIDE + V_PAD)
    K_OFF = 0
    V_OFF = k_halves  # V^T, double-buffered: tile it uses V_OFF + (it & 1) * V_BUF
    V_BUF = v_halves
    P_OFF = V_OFF + 2 * v_halves
    f32x4 = T.vec(4, T.f32)
    i32x4 = T.vec(4, T.i32)
    bf2 = T.vec(2, T.bf16)
    i16x2 = T.vec(2, T.i16)
    perm = ir.Attribute.parse("#rocdl<mfma_perm_b none>")
    u8p = fx.PointerType.get(T.i8, 1, 16)
    f16p = fx.PointerType.get(T.f16, 1, 2)

    def mfma(a, b, c):
        return fx.Vector(rocdl.mfma_f32_16x16x8bf16_(f32x4, a, b, c, 0, 0, perm))

    def pair(ptr, off):
        # a packed bf16 pair as an MFMA operand (vector<2xi16>)
        v = fx.Vector(llvm.load(bf2, (ptr + off).llvm_ptr, alignment=4))
        return fx.Vector(arith.bitcast(i16x2, v.ir_value()))

    def barrier():
        llvm.inline_asm(
            res=None,
            operands_=[],
            asm_string="s_waitcnt lgkmcnt(0)\ns_barrier",
            constraints="~{memory}",
            has_side_effects=True,
        )

    def waitlds():
        llvm.inline_asm(
            res=None,
            operands_=[],
            asm_string="s_waitcnt lgkmcnt(0)",
            constraints="~{memory}",
            has_side_effects=True,
        )

    def ubyte_f32(word, b):
        return fx.Float32(
            llvm.inline_asm(T.f32, [_raw(word)], f"v_cvt_f32_ubyte{b} $0, $1", "=v,v")
        )

    def dq4(word, sc, os_, hi):
        """Four codes of a word (low or high nibbles) as bf16: fma(code, scale, offset * scale)."""
        w = (
            (word >> fx.Int32(4)) & fx.Int32(0x0F0F0F0F)
            if hi
            else word & fx.Int32(0x0F0F0F0F)
        )
        return fx.Vector.from_elements(
            [_bf16(_fma(ubyte_f32(w, b), sc, os_)) for b in range(4)]
        )

    lds = fx.SharedAllocator().allocate({1: _Smem, 2: _Smem2}[rg]).peek()
    lbp = lds.w.ptr
    tid = fx.Int32(fx.gpu.thread_id("x"))
    lane = tid & 63
    wave = tid >> 6
    lrow = lane & 15  # the MFMA lane: A row / B column; in C, the column
    lh = lane >> 4  # the MFMA lane: the k pair; in C, the row group 4 * lh .. +3
    target = fx.Int32(fx.gpu.block_id("x"))
    head = fx.Int32(fx.gpu.block_id("y"))
    segm = fx.Int32(fx.gpu.block_id("z"))
    neg_inf = fx.Float32(float("-inf"))
    zero = fx.Float32(0.0)
    one = fx.Float32(1.0)
    zero4 = fx.Vector.from_elements([zero] * 4)

    # ---- the sequence: the largest whose first query block is not past this one
    seq = scf.ForOp(
        fx.Int32(0).ir_value(),
        num_seqs.ir_value(),
        fx.Int32(1).ir_value(),
        [fx.Int32(0).ir_value()],
    )
    with ir.InsertionPoint(seq.body):
        i = fx.Int32(seq.induction_variable)
        first = fx.Int32((cu + i).load()) // fx.Int32(block_q) + i
        scf.YieldOp([_raw(_isel(first <= target, i, fx.Int32(seq.inner_iter_args[0])))])
    seq_idx = fx.Int32(seq.results[0])
    cur_start = fx.Int32((cu + seq_idx).load())
    cur_stop = fx.Int32((cu + seq_idx + 1).load())
    qlen = cur_stop - cur_start
    qlocal = target - (cur_start // fx.Int32(block_q) + seq_idx)
    seq_len = fx.Int32((sl + seq_idx).load())
    context_len = seq_len - qlen
    # ``align``: the query blocks start at the multiple of eight before the chunk
    # (an absolute grid over the token positions), so a row's block -- and its
    # segments -- are the same under any chunking; the rows before the chunk are
    # padding. ``0``: the blocks start at the chunk's first row (a decode step).
    adj = (context_len - (context_len // fx.Int32(8)) * fx.Int32(8)) * fx.Int32(align)
    q0 = qlocal * fx.Int32(block_q) - adj  # the block's first query from the chunk's first
    run = q0 < qlen
    body = scf.IfOp(_raw(run))
    with ir.InsertionPoint(body.then_block):
        span = context_len + q0 + fx.Int32(block_q)  # last query + 1
        max_prefix = _isel(span < seq_len, span, seq_len)
        num_tiles = _cdiv(max_prefix, fx.Int32(TILE))
        lo = fx.Int32(0)
        hi = num_tiles
        if nseg > 0:
            # The segments partition the range up to this query block's own end (its
            # last query + 1), never up to the sequence length -- the chunk's end. A
            # segment is a summation order: by the sequence length the same query rows
            # came out 1.14 BF16 units apart between a chunk that ends at them and one
            # that ends later, and a prompt prefilled in 512-token chunks continued
            # differently from the same prompt in 2048-token chunks. Chunk boundaries
            # are 128-aligned, so a query block's rows are the same under any chunking.
            # At a decode step (eight query tokens a sequence) the block's end is the
            # sequence length: the decode route's segments are what they were.
            tiles_per_seg = _cdiv(max_prefix, fx.Int32(nseg * TILE))
            lo = segm * tiles_per_seg
            hi = _isel(
                tiles_per_seg * (segm + fx.Int32(1)) < num_tiles,
                tiles_per_seg * (segm + fx.Int32(1)),
                num_tiles,
            )
        first_pos = context_len + q0
        # the block's last tile, when partial, is masked for validity as well
        full_hi = hi - fx.Int32(1)
        full_hi = _isel(
            full_hi * fx.Int32(TILE) + fx.Int32(TILE) > max_prefix, full_hi, hi
        )
        # tiles from the one holding the block's first query on take the causal mask
        safe_hi = _isel(
            (first_pos + fx.Int32(1)) // fx.Int32(TILE) < full_hi,
            (first_pos + fx.Int32(1)) // fx.Int32(TILE),
            full_hi,
        )
        # this segment's ranges: [lo, safe_hi) unmasked, [max(lo, safe_hi), full_hi) with the
        # causal mask, then the partial tile hi - 1 alone.  An empty segment runs nothing
        # (and stores an empty result), where the Triton kernel would run the masked range.
        safe_lo = _isel(lo > safe_hi, lo, safe_hi)
        n_safe = _imax(fx.Int32(0), _imin(safe_hi, hi) - lo)
        n_masked = _imax(fx.Int32(0), _imin(full_hi, hi) - safe_lo)
        # the partial last tile belongs to the segment that holds it
        n_iter = (
            n_safe
            + n_masked
            + _isel((full_hi != hi) & (lo < hi), fx.Int32(1), fx.Int32(0))
        )

        def tile_at(it):
            """The tile of iteration ``it`` in this segment."""
            return _isel(
                it < n_safe,
                lo + it,
                _isel(
                    it < n_safe + n_masked, safe_lo + (it - n_safe), hi - fx.Int32(1)
                ),
            )

        def tile_clamped(it):
            """The tile of iteration ``it``, or the last one once ``it`` is past the end."""
            return _imin(_imax(tile_at(it), fx.Int32(0)), hi - fx.Int32(1))

        last_block = (seq_len - fx.Int32(1)) // fx.Int32(128)

        def blk_index(j):
            """The cache block holding tile ``j``'s first token."""
            return _imin(j * fx.Int32(TILE) // fx.Int32(128), last_block)

        def load_blk(j):
            return fx.Int32(
                (bt + fx.Int64(seq_idx) * bt_stride + fx.Int64(blk_index(j))).load()
            )

        def in_chunk(pos):
            """A query row of this chunk (not the padding before it, not past its end)."""
            return (pos > fx.Int32(-1)) & (pos < qlen)

        # ---- Q as MFMA A operands: lane l holds row (base + lrow)'s dims 8 * s + 2 * lh .. +1
        qw = 16 * rg  # rows a wavefront
        qa = []
        for g in range(rg):
            r16 = fx.Int32(qw) * wave + fx.Int32(16) * g + lrow
            qpos = q0 + r16 // fx.Int32(qpk)
            hidx = head * fx.Int32(qpk) + r16 - (r16 // fx.Int32(qpk)) * fx.Int32(qpk)
            qbase = (
                q + fx.Int64(cur_start + qpos) * q_stride0 + fx.Int64(hidx) * q_stride1
            )
            ql = scf.IfOp(
                _raw(in_chunk(qpos)), results_=[bf2] * 16, has_else=True
            )
            with ir.InsertionPoint(ql.then_block):
                scf.YieldOp(
                    [
                        _raw(
                            fx.Vector(
                                llvm.load(
                                    bf2,
                                    (
                                        qbase
                                        + fx.Int64(fx.Int32(8 * s) + fx.Int32(2) * lh)
                                    ).llvm_ptr,
                                    alignment=4,
                                )
                            )
                        )
                        for s in range(16)
                    ]
                )
            with ir.InsertionPoint(ql.else_block):
                scf.YieldOp(
                    [_raw(fx.Vector.from_elements([fx.BFloat16(0.0)] * 2))] * 16
                )
            qa.append(
                [fx.Vector(arith.bitcast(i16x2, ql.results[s])) for s in range(16)]
            )

        # ---- the rows this lane holds scores of (``base_g + 4 * lh + i``), and their query positions
        krow = [
            fx.Int32(qw) * wave + fx.Int32(16) * g + fx.Int32(4) * lh for g in range(rg)
        ]
        log2e = fx.Float32(LOG2E)
        qabs = [
            [
                context_len + q0 + (krow[g] + fx.Int32(i)) // fx.Int32(qpk)
                for i in range(4)
            ]
            for g in range(rg)
        ]

        rok = [
            [in_chunk(q0 + (krow[g] + fx.Int32(i)) // fx.Int32(qpk)) for i in range(4)]
            for g in range(rg)
        ]

        # ---- one thread fetches and dequantizes one (token, 32-dim group) of K or of V
        is_v = tid >= fx.Int32(128)
        is_k = tid < fx.Int32(128)
        t7 = tid & fx.Int32(127)
        tok = t7 >> fx.Int32(2)  # 0 .. 31
        grp = t7 & fx.Int32(3)  # 0 .. 3

        def addr_parts(
            c_blk, c_slot, c_head, s_blk, s_slot, s_head, o_blk, o_slot, o_head
        ):
            two = fx.Int64(2)  # the fp16 strides are elements: bytes are twice that
            return (
                fx.Int64(head) * c_head
                + fx.Int64(grp) * fx.Int64(16)
                + fx.Int64(tok) * c_slot,
                c_blk,
                fx.Int64(32) * c_slot,
                two
                * (fx.Int64(head) * s_head + fx.Int64(grp) + fx.Int64(tok) * s_slot),
                two * s_blk,
                two * fx.Int64(32) * s_slot,
                two
                * (fx.Int64(head) * o_head + fx.Int64(grp) + fx.Int64(tok) * o_slot),
                two * o_blk,
                two * fx.Int64(32) * o_slot,
            )

        kp = addr_parts(
            kc_blk, kc_slot, kc_head, ks_blk, ks_slot, ks_head, ko_blk, ko_slot, ko_head
        )
        vp = addr_parts(
            vc_blk, vc_slot, vc_head, vs_blk, vs_slot, vs_head, vo_blk, vo_slot, vo_head
        )
        parts = tuple(_sel64(is_v, a, b) for a, b in zip(vp, kp))
        base_c, blk_c, step_c, base_s, blk_s, step_s, base_o, blk_o, step_o = parts
        base_c = base_c + _sel64(
            is_v, fx.Int64(fx.ptrtoint(vc)), fx.Int64(fx.ptrtoint(kc))
        )
        base_s = base_s + _sel64(
            is_v, fx.Int64(fx.ptrtoint(vs)), fx.Int64(fx.ptrtoint(ks))
        )
        base_o = base_o + _sel64(
            is_v, fx.Int64(fx.ptrtoint(vo)), fx.Int64(fx.ptrtoint(ko))
        )

        def fetch_tile(j, blk):
            """The raw codes, scale and offset of this thread's (token, group) in tile ``j``:
            three unconditional loads from a valid slot, consumed an iteration later."""
            tib = fx.Int64(j & fx.Int32(3))  # the tile's index within its block
            b64 = fx.Int64(blk)
            codes = fx.Vector(
                llvm.load(
                    i32x4,
                    fx.inttoptr(u8p, base_c + b64 * blk_c + tib * step_c).llvm_ptr,
                    alignment=16,
                )
            )
            sc = fx.Float32(
                fx.Float16(
                    llvm.load(
                        T.f16,
                        fx.inttoptr(f16p, base_s + b64 * blk_s + tib * step_s).llvm_ptr,
                        alignment=2,
                    )
                )
            )
            of = fx.Float32(
                fx.Float16(
                    llvm.load(
                        T.f16,
                        fx.inttoptr(f16p, base_o + b64 * blk_o + tib * step_o).llvm_ptr,
                        alignment=2,
                    )
                )
            )
            return [codes, sc, of]

        def dq_input(words, sc, of, valid):
            """A token past the tile's valid ones stages zeros (the Triton kernel's masked loads)."""
            keep = _isel(valid, fx.Int32(-1), fx.Int32(0))
            words = words & fx.Vector.from_elements([keep] * 4)
            return words, _fsel(valid, sc, zero) * _fsel(valid, of, zero)

        def stage_k(koff, raw, valid):
            """K by token (Q.K^T's B operand); the K threads."""
            if mode & 4:
                return
            words, os_ = dq_input(raw[0], raw[1], raw[2], valid)
            part = scf.IfOp(_raw(is_k))
            with ir.InsertionPoint(part.then_block):
                kbase = (
                    lbp + K_OFF + koff + tok * fx.Int32(K_STRIDE) + fx.Int32(32) * grp
                )
                for w in range(4):
                    lo4 = dq4(words[w], raw[1], os_, False)
                    hi4 = dq4(words[w], raw[1], os_, True)
                    for b in range(2):  # two 8-byte stores in dim order
                        v = fx.Vector.from_elements(
                            [lo4[2 * b], hi4[2 * b], lo4[2 * b + 1], hi4[2 * b + 1]]
                        )
                        llvm.store(
                            v.ir_value(),
                            (kbase + fx.Int32(8 * w + 4 * b)).llvm_ptr,
                            alignment=8,
                        )
                scf.YieldOp([])

        def stage_v(voff, raw, valid):
            """V^T by dim (P.V's B operand) into the buffer at ``voff``; the V threads."""
            if mode & 4:
                return
            words, os_ = dq_input(raw[0], raw[1], raw[2], valid)
            part = scf.IfOp(_raw(is_v))
            with ir.InsertionPoint(part.then_block):
                vbase = lbp + V_OFF + voff + grp * fx.Int32(V_PAD)
                for w in range(4):
                    lo4 = dq4(
                        words[w], raw[1], os_, False
                    )  # dims 32 * grp + 8 * w + {0, 2, 4, 6}
                    hi4 = dq4(
                        words[w], raw[1], os_, True
                    )  # dims 32 * grp + 8 * w + {1, 3, 5, 7}
                    for b in range(4):
                        d = fx.Int32(32) * grp + fx.Int32(8 * w + 2 * b)
                        (vbase + d * fx.Int32(V_STRIDE) + tok).store(lo4[b])
                        (vbase + (d + fx.Int32(1)) * fx.Int32(V_STRIDE) + tok).store(
                            hi4[b]
                        )
                scf.YieldOp([])

        def qk(koff):
            """This wavefront's rows against the K buffer at ``koff``: per row group and column
            block sixteen chained MFMAs."""
            acc = [[zero4 for _ in range(2)] for _ in range(rg)]
            if mode & 2:
                return acc
            bs = [
                [
                    pair(
                        lbp,
                        K_OFF
                        + koff
                        + (lrow + fx.Int32(16) * n) * fx.Int32(K_STRIDE)
                        + fx.Int32(8 * s)
                        + fx.Int32(2) * lh,
                    )
                    for s in range(16)
                ]
                for n in range(2)
            ]
            for g in range(rg):
                for n in range(2):
                    a = zero4
                    for s in range(16):
                        a = mfma(qa[g][s], bs[n][s], a)
                    acc[g][n] = a
            return acc

        # ---- prologue: tile 0 fetched and staged, tile 1 fetched (staged after the first Q.K^T)
        tc0 = tile_clamped(fx.Int32(0))
        raw_a = fetch_tile(tc0, load_blk(tc0))
        tc1 = tile_clamped(fx.Int32(1))
        raw_b = fetch_tile(tc1, load_blk(tc1))
        barrier()
        stage_k(fx.Int32(0), raw_a, tc0 * fx.Int32(TILE) + tok < max_prefix)
        stage_v(fx.Int32(0), raw_a, tc0 * fx.Int32(TILE) + tok < max_prefix)

        acc0 = [[zero4 for _ in range(8)] for _ in range(rg)]
        m0 = [[neg_inf] * 4 for _ in range(rg)]
        l0 = [[one] * 4 for _ in range(rg)]
        na = 8 * rg
        loop = scf.ForOp(
            fx.Int32(0).ir_value(),
            n_iter.ir_value(),
            fx.Int32(1).ir_value(),
            [v.ir_value() for g in range(rg) for v in acc0[g]]
            + [v.ir_value() for g in range(rg) for v in m0[g]]
            + [v.ir_value() for g in range(rg) for v in l0[g]]
            + [raw_b[0].ir_value(), raw_b[1].ir_value(), raw_b[2].ir_value()],
        )
        with ir.InsertionPoint(loop.body):
            it = fx.Int32(loop.induction_variable)
            t = tile_at(it)
            args = loop.inner_iter_args
            acc = [[fx.Vector(args[8 * g + n]) for n in range(8)] for g in range(rg)]
            m = [
                [fx.Float32(args[na + 4 * g + i]) for i in range(4)] for g in range(rg)
            ]
            l = [
                [fx.Float32(args[na + 4 * rg + 4 * g + i]) for i in range(4)]
                for g in range(rg)
            ]
            b0 = na + 8 * rg
            raw_b = (
                fx.Vector(args[b0]),
                fx.Float32(args[b0 + 1]),
                fx.Float32(args[b0 + 2]),
            )  # tile it + 1
            voff_cur = (it & fx.Int32(1)) * fx.Int32(V_BUF)  # tile it's V^T buffer
            voff_nxt = ((it + fx.Int32(1)) & fx.Int32(1)) * fx.Int32(
                V_BUF
            )  # the next tile's (the one tile it - 1 used)

            # the tile staged last iteration is visible to every wavefront
            barrier()
            # ---- Q.K^T of this tile, issued: its MFMAs run under the staging below
            accq = qk(fx.Int32(0))
            # every wavefront has read K (tile it), and V^T's other buffer was read by the
            # P.V of tile it - 1, issued before the last loop edge
            barrier()
            tn = tile_clamped(it + fx.Int32(1))
            valid_n = tn * fx.Int32(TILE) + tok < max_prefix
            stage_k(fx.Int32(0), raw_b, valid_n)
            stage_v(voff_nxt, raw_b, valid_n)
            # the tile after's block table entry is issued now; its loads wait for nothing
            blk_next = load_blk(tile_clamped(it + fx.Int32(2)))

            # ---- softmax_step a row group on this lane's four rows and two column blocks
            unsafe = it >= n_safe
            # the last key a row sees on the tiles that take the causal mask: itself when it is a
            # real row, nothing when it is padding; +inf where no mask applies
            bound = [
                [
                    _isel(
                        unsafe,
                        _isel(
                            rok[g][i],
                            _imin(qabs[g][i], max_prefix - fx.Int32(1)),
                            fx.Int32(-1),
                        ),
                        fx.Int32(0x7FFFFFFF),
                    )
                    for i in range(4)
                ]
                for g in range(rg)
            ]
            m_new, alpha, l_new, p_all = [], [], [], []
            for g in range(rg):
                if mode & 8:  # diagnostic: no softmax arithmetic (P = 1, alpha = 1)
                    m_new.append(list(m[g]))
                    alpha.append([one] * 4)
                    p_all.append([[one] * 4 for _ in range(2)])
                    l_new.append([l[g][i] + fx.Float32(32.0) for i in range(4)])
                else:
                    # scores S = scale * dot (one rounding), -inf under the causal mask on the unsafe tiles
                    sval = []
                    for n in range(2):
                        row = []
                        tok_abs = t * fx.Int32(TILE) + fx.Int32(16) * n + lrow
                        for i in range(4):
                            v = scale * accq[g][n][i]
                            row.append(_fsel(tok_abs > bound[g][i], neg_inf, v))
                        sval.append(row)
                    rmax = [_fmax(sval[0][i], sval[1][i]) for i in range(4)]
                    for o in (
                        1,
                        2,
                        4,
                        8,
                    ):  # the row's sixteen column lanes, four exchanges issued together
                        rd = [_wave_read(rmax[i], lane ^ fx.Int32(o)) for i in range(4)]
                        rmax = [_fmax(rmax[i], rd[i]) for i in range(4)]
                    m_new.append([_fmax(m[g][i], rmax[i]) for i in range(4)])
                    safe_m = [
                        _fsel(m_new[g][i] > neg_inf, m_new[g][i], zero)
                        for i in range(4)
                    ]
                    alpha.append(
                        [_fexp((m[g][i] - safe_m[i]) * log2e) for i in range(4)]
                    )
                    p_all.append(
                        [
                            [_fexp((sval[n][i] - safe_m[i]) * log2e) for i in range(4)]
                            for n in range(2)
                        ]
                    )
                    lsum = [p_all[g][0][i] + p_all[g][1][i] for i in range(4)]
                    for o in (1, 2, 4, 8):
                        rd = [_wave_read(lsum[i], lane ^ fx.Int32(o)) for i in range(4)]
                        lsum = [lsum[i] + rd[i] for i in range(4)]
                    l_new.append(
                        [_fma(l[g][i], alpha[g][i], lsum[i]) for i in range(4)]
                    )
                # the accumulator scaled by alpha, and P (rounded to BF16) staged as the A operand
                acc[g] = [
                    fx.Vector.from_elements(
                        [acc[g][n][i] * alpha[g][i] for i in range(4)]
                    )
                    for n in range(8)
                ]
                for i in range(4):
                    prow = (krow[g] + fx.Int32(i)) * fx.Int32(P_STRIDE)
                    for n in range(2):
                        (lbp + P_OFF + prow + lrow + fx.Int32(16) * n).store(
                            _bf16(p_all[g][n][i])
                        )
            if not mode & 1:
                # P.V: per row group, four chained MFMAs a 16-dim column block
                for g in range(rg):
                    pa = [
                        pair(
                            lbp,
                            P_OFF
                            + (krow[g] - fx.Int32(4) * lh + lrow) * fx.Int32(P_STRIDE)
                            + fx.Int32(8 * sp)
                            + fx.Int32(2) * lh,
                        )
                        for sp in range(4)
                    ]
                    for n in range(8):
                        vrow = (fx.Int32(16) * n + lrow) * fx.Int32(
                            V_STRIDE
                        ) + fx.Int32((n >> 1) * V_PAD)
                        vb = [
                            pair(
                                lbp,
                                V_OFF
                                + voff_cur
                                + vrow
                                + fx.Int32(8 * sp)
                                + fx.Int32(2) * lh,
                            )
                            for sp in range(4)
                        ]
                        a = acc[g][n]
                        for sp in range(4):
                            a = mfma(pa[sp], vb[sp], a)
                        acc[g][n] = a

            # ---- the raw words of tile it + 2 (issued here, consumed after the next loop edge,
            # whose wait for the accumulators also covers these loads)
            nf = fetch_tile(tile_clamped(it + fx.Int32(2)), blk_next)
            scf.YieldOp(
                [_raw(acc[g][n]) for g in range(rg) for n in range(8)]
                + [m_new[g][i].ir_value() for g in range(rg) for i in range(4)]
                + [l_new[g][i].ir_value() for g in range(rg) for i in range(4)]
                + [nf[0].ir_value(), nf[1].ir_value(), nf[2].ir_value()]
            )

        args = loop.results
        acc = [[fx.Vector(args[8 * g + n]) for n in range(8)] for g in range(rg)]
        m = [[fx.Float32(args[na + 4 * g + i]) for i in range(4)] for g in range(rg)]
        l = [
            [fx.Float32(args[na + 4 * rg + 4 * g + i]) for i in range(4)]
            for g in range(rg)
        ]

        # ---- outputs: this lane's four rows a row group, each at dims 16 * n + lrow
        for g in range(rg):
            for i in range(4):
                r = krow[g] + fx.Int32(i)
                r_q = q0 + r // fx.Int32(qpk)
                h_r = head * fx.Int32(qpk) + r - (r // fx.Int32(qpk)) * fx.Int32(qpk)
                st = scf.IfOp(_raw(in_chunk(r_q)))
                with ir.InsertionPoint(st.then_block):
                    tok_o = cur_start + r_q
                    if nseg == 0:
                        obase = (
                            out
                            + fx.Int64(tok_o) * o_stride0
                            + fx.Int64(h_r) * o_stride1
                        )
                        for n in range(8):
                            (obase + fx.Int64(fx.Int32(16) * n + lrow)).store(
                                _bf16(acc[g][n][i] / l[g][i])
                            )
                    else:
                        obase = (
                            so
                            + fx.Int64(tok_o) * fx.Int64(num_qheads * nseg * HEAD)
                            + fx.Int64(h_r) * fx.Int64(nseg * HEAD)
                            + fx.Int64(segm) * fx.Int64(HEAD)
                        )
                        for n in range(8):
                            (obase + fx.Int64(fx.Int32(16) * n + lrow)).store(
                                acc[g][n][i]
                            )
                        sbase = (
                            fx.Int64(tok_o) * fx.Int64(num_qheads * nseg)
                            + fx.Int64(h_r) * fx.Int64(nseg)
                            + fx.Int64(segm)
                        )
                        (sm + sbase).store(m[g][i])
                        (se + sbase).store(l[g][i])
                    scf.YieldOp([])
        scf.YieldOp([])


KERNEL_ARGS = [
    "q",
    "q_stride0",
    "q_stride1",
    "num_qheads",
    "kc",
    "ks",
    "ko",
    "vc",
    "vs",
    "vo",
    "bt",
    "cu",
    "sl",
    "out",
    "o_stride0",
    "o_stride1",
    "so",
    "sm",
    "se",
    "scale",
    "kc_blk",
    "kc_slot",
    "kc_head",
    "ks_blk",
    "ks_slot",
    "ks_head",
    "ko_blk",
    "ko_slot",
    "ko_head",
    "vc_blk",
    "vc_slot",
    "vc_head",
    "vs_blk",
    "vs_slot",
    "vs_head",
    "vo_blk",
    "vo_slot",
    "vo_head",
    "bt_stride",
    "num_seqs",
]


@cache
def _kernel(nseg, qpk, rg, kdb, mode=0, align=0):
    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def attn(
        q: fx.Pointer,
        q_stride0: fx.Int64,
        q_stride1: fx.Int64,
        num_qheads: fx.Int32,
        kc: fx.Pointer,
        ks: fx.Pointer,
        ko: fx.Pointer,
        vc: fx.Pointer,
        vs: fx.Pointer,
        vo: fx.Pointer,
        bt: fx.Pointer,
        cu: fx.Pointer,
        sl: fx.Pointer,
        out: fx.Pointer,
        o_stride0: fx.Int64,
        o_stride1: fx.Int64,
        so: fx.Pointer,
        sm: fx.Pointer,
        se: fx.Pointer,
        scale: fx.Float32,
        kc_blk: fx.Int64,
        kc_slot: fx.Int64,
        kc_head: fx.Int64,
        ks_blk: fx.Int64,
        ks_slot: fx.Int64,
        ks_head: fx.Int64,
        ko_blk: fx.Int64,
        ko_slot: fx.Int64,
        ko_head: fx.Int64,
        vc_blk: fx.Int64,
        vc_slot: fx.Int64,
        vc_head: fx.Int64,
        vs_blk: fx.Int64,
        vs_slot: fx.Int64,
        vs_head: fx.Int64,
        vo_blk: fx.Int64,
        vo_slot: fx.Int64,
        vo_head: fx.Int64,
        bt_stride: fx.Int64,
        num_seqs: fx.Int32,
    ):
        _attn(
            nseg,
            mode,
            qpk,
            rg,
            kdb,
            align,
            q,
            q_stride0,
            q_stride1,
            num_qheads,
            kc,
            ks,
            ko,
            vc,
            vs,
            vo,
            bt,
            cu,
            sl,
            out,
            o_stride0,
            o_stride1,
            so,
            sm,
            se,
            scale,
            kc_blk,
            kc_slot,
            kc_head,
            ks_blk,
            ks_slot,
            ks_head,
            ko_blk,
            ko_slot,
            ko_head,
            vc_blk,
            vc_slot,
            vc_head,
            vs_blk,
            vs_slot,
            vs_head,
            vo_blk,
            vo_slot,
            vo_head,
            bt_stride,
            num_seqs,
        )

    @flyc.jit
    def launch(
        q: fx.Pointer,
        q_stride0: fx.Int64,
        q_stride1: fx.Int64,
        num_qheads: fx.Int32,
        kc: fx.Pointer,
        ks: fx.Pointer,
        ko: fx.Pointer,
        vc: fx.Pointer,
        vs: fx.Pointer,
        vo: fx.Pointer,
        bt: fx.Pointer,
        cu: fx.Pointer,
        sl: fx.Pointer,
        out: fx.Pointer,
        o_stride0: fx.Int64,
        o_stride1: fx.Int64,
        so: fx.Pointer,
        sm: fx.Pointer,
        se: fx.Pointer,
        scale: fx.Float32,
        kc_blk: fx.Int64,
        kc_slot: fx.Int64,
        kc_head: fx.Int64,
        ks_blk: fx.Int64,
        ks_slot: fx.Int64,
        ks_head: fx.Int64,
        ko_blk: fx.Int64,
        ko_slot: fx.Int64,
        ko_head: fx.Int64,
        vc_blk: fx.Int64,
        vc_slot: fx.Int64,
        vc_head: fx.Int64,
        vs_blk: fx.Int64,
        vs_slot: fx.Int64,
        vs_head: fx.Int64,
        vo_blk: fx.Int64,
        vo_slot: fx.Int64,
        vo_head: fx.Int64,
        bt_stride: fx.Int64,
        num_seqs: fx.Int32,
        grid_x: fx.Int32,
        num_kv_heads: fx.Int32,
        grid_z: fx.Int32,
        stream: fx.Stream,
    ):
        attn(
            q,
            q_stride0,
            q_stride1,
            num_qheads,
            kc,
            ks,
            ko,
            vc,
            vs,
            vo,
            bt,
            cu,
            sl,
            out,
            o_stride0,
            o_stride1,
            so,
            sm,
            se,
            scale,
            kc_blk,
            kc_slot,
            kc_head,
            ks_blk,
            ks_slot,
            ks_head,
            ko_blk,
            ko_slot,
            ko_head,
            vc_blk,
            vc_slot,
            vc_head,
            vs_blk,
            vs_slot,
            vs_head,
            vo_blk,
            vo_slot,
            vo_head,
            bt_stride,
            num_seqs,
        ).launch(
            grid=(grid_x, num_kv_heads, grid_z), block=(THREADS, 1, 1), stream=stream
        )

    return launch


def q4_attn_prefill(
    q,
    k_codes,
    k_scales,
    k_offsets,
    v_codes,
    v_scales,
    v_offsets,
    block_table,
    cu_seqlens_q,
    seqused_k,
    out,
    softmax_scale,
    *,
    segm_output=None,
    segm_max=None,
    segm_expsum=None,
    mode=0,
    rg=1,
    kdb=0,
    align=0,
):
    """Prefill-shaped batches (many query tokens a sequence) over the q4_gs32_zpf16 cache.

    q, out: [tokens, heads, 128] bf16; the six cache views of ``cache_views``; block_table,
    cu_seqlens_q, seqused_k int32.  Without segment buffers the output is ``out``; with
    ``segm_output [tokens, heads, nseg, 128]``, ``segm_max`` and ``segm_expsum
    [tokens, heads, nseg]`` fp32, the block writes one K/V segment each and
    ``reduce_segments`` combines them.  ``rg`` row groups of sixteen a wavefront,
    ``kdb`` a double K buffer.

    ``mode`` bits are compile-time diagnostics, not modes to serve with.
    ``align=1``: the K/V segments are cut at the query blocks of an absolute
    grid over the token positions (a prefill chunk: the same rows read the same
    whatever chunk they fall in); ``0``: at the blocks from the chunk's first
    row (a decode step, whose eight rows end at the sequence length)."""
    nseg = 0 if segm_max is None else segm_max.shape[2]
    num_qheads, num_kv_heads = q.shape[1], v_codes.shape[2]
    qpk = num_qheads // num_kv_heads
    block_q = _rows(rg) // qpk
    if q.shape[2] != HEAD or v_codes.shape[1] != 128:
        raise ValueError("the prefill kernel takes head 128 and page 128")
    if num_qheads != qpk * num_kv_heads or qpk not in (2, 4, 8, 16):
        raise ValueError("need 2, 4, 8 or 16 query heads a K/V head")
    if nseg > 0 and (
        segm_max.shape[1] != num_qheads
        or segm_output.shape[1] != num_qheads
        or segm_output.shape[0] < q.shape[0]
        or segm_max.shape[0] < q.shape[0]
    ):
        raise ValueError(
            "segment buffers must hold every query token and one entry a query head"
        )
    if block_table.dtype != torch.int32 or cu_seqlens_q.dtype != torch.int32:
        raise ValueError("int32 block table and query start lengths")
    for t, want in (
        (q, torch.bfloat16),
        (out, torch.bfloat16),
        (k_codes, torch.uint8),
        (v_codes, torch.uint8),
        (k_scales, torch.float16),
        (k_offsets, torch.float16),
        (v_scales, torch.float16),
        (v_offsets, torch.float16),
        (seqused_k, torch.int32),
    ):
        if t.dtype != want:
            raise ValueError(f"expected {want}, got {t.dtype}")
    if nseg > 0:
        for t in (segm_output, segm_max, segm_expsum):
            if t.dtype != torch.float32:
                raise ValueError(f"expected float32 segment buffers, got {t.dtype}")
    num_seqs = len(seqused_k)

    def ptr(t, ty, al=16):
        return flyc.from_c_void_p(ty, t.data_ptr(), assumed_align=al)

    direct = nseg == 0
    so = out if direct else segm_output
    sm = out if direct else segm_max
    se = out if direct else segm_expsum
    args = dict(
        q=ptr(q, fx.BFloat16, 8),
        q_stride0=q.stride(0),
        q_stride1=q.stride(1),
        num_qheads=num_qheads,
        kc=ptr(k_codes, fx.Uint8),
        ks=ptr(k_scales, fx.Float16, 8),
        ko=ptr(k_offsets, fx.Float16, 8),
        vc=ptr(v_codes, fx.Uint8),
        vs=ptr(v_scales, fx.Float16, 8),
        vo=ptr(v_offsets, fx.Float16, 8),
        bt=ptr(block_table, fx.Int32, 4),
        cu=ptr(cu_seqlens_q, fx.Int32, 4),
        sl=ptr(seqused_k, fx.Int32, 4),
        out=ptr(out, fx.BFloat16, 8),
        o_stride0=out.stride(0),
        o_stride1=out.stride(1),
        so=ptr(so, fx.BFloat16 if direct else fx.Float32),
        sm=ptr(sm, fx.BFloat16 if direct else fx.Float32, 8 if direct else 4),
        se=ptr(se, fx.BFloat16 if direct else fx.Float32, 8 if direct else 4),
        scale=softmax_scale,
        kc_blk=k_codes.stride(0),
        kc_slot=k_codes.stride(1),
        kc_head=k_codes.stride(2),
        ks_blk=k_scales.stride(0),
        ks_slot=k_scales.stride(1),
        ks_head=k_scales.stride(2),
        ko_blk=k_offsets.stride(0),
        ko_slot=k_offsets.stride(1),
        ko_head=k_offsets.stride(2),
        vc_blk=v_codes.stride(0),
        vc_slot=v_codes.stride(1),
        vc_head=v_codes.stride(2),
        vs_blk=v_scales.stride(0),
        vs_slot=v_scales.stride(1),
        vs_head=v_scales.stride(2),
        vo_blk=v_offsets.stride(0),
        vo_slot=v_offsets.stride(1),
        vo_head=v_offsets.stride(2),
        bt_stride=block_table.stride(0),
        num_seqs=num_seqs,
        grid_x=q.shape[0] // block_q + num_seqs,
        num_kv_heads=num_kv_heads,
        grid_z=max(nseg, 1),
        stream=fx.Stream(torch.cuda.current_stream(q.device)),
    )
    _run_compiled(
        _kernel(nseg, qpk, rg, kdb, mode, align),
        *[
            args[n]
            for n in KERNEL_ARGS + ["grid_x", "num_kv_heads", "grid_z", "stream"]
        ],
    )
