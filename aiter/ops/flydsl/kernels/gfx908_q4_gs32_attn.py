# SPDX-License-Identifier: Apache-2.0
"""q4_gs32_zpf16 attention for gfx908 in FlyDSL: the decode/verify path of the Triton kernel
``_attn_q4_gs32_tiled`` (int8-vllm vllm/v1/attention/ops/q4_gs32_zpf16.py; 16 query rows,
32-token tiles, four warps), operation for operation, one program per (query block, K/V head,
segment) with 256 threads.

A program owns sixteen query rows (two tokens x eight query heads of one K/V head at GQA 8,
four tokens at GQA 4) and one segment of the sequence's K/V.  Per tile:

- the raw tile is fetched three tiles ahead by unconditional loads that nothing waits for, one
  (token, 32-dim group) a thread, K and V split; its block table entry, a dependent load, is
  carried a loop iteration ahead in a register;
- Q.K^T is the Triton kernel's one MFMA chain, dot(Q_s0, K_s0^T) then dot(Q_s1, K_s1^T)
  accumulating onto it (the second ``tt.dot`` takes the first as its accumulator), run a tile
  ahead: wavefront w (w < 2) takes token half w over both dim streams in 16 chained MFMAs
  whose B operands are loaded first, and the scores stay in the accumulator until this tile's
  softmax and P.V are through with the single score plane.  The MFMA pipe thus works under
  the softmax's latency chain, and no MFMA column is wasted (the Triton layout has every
  wavefront compute all 32 columns and keep a quarter).  Q's operand pairs live in registers;
- all 256 threads dequantize the q4 tile (one token and one 32-dim group a thread, K and V
  split): ``bf16(fma(code, scale, offset * scale))`` with the bf16 rounded to nearest even (the
  backend's fp32 -> bf16).  K by token for the Q.K^T B operand, in a double buffer the K
  threads fill with the tile after next once this tile's P.V is done; V^T by stream position
  for P.V, in a single buffer the V threads fill with the next tile at the same point;
- ``softmax_step`` as the Triton compiler lowered it: S = scale * (dot + dot) with one
  rounding for the row maximum; P's argument is fma(scale, raw, -m) where no mask intervenes
  and the rounded S minus m where the causal mask does; ``tl.exp`` is v_exp_f32(x * log2e)
  (ldexp(v_exp_f32(fma(x, log2e, 64)), -64) below -126); the row sum is Triton's tree for this
  layout: a lane holds eight columns of a row ({4c .. 4c + 3} of each token half),
  W = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)), l_j = (W_c + W_c^2) + (W_c^1 + W_c^3)
  over the row's four lanes, and L = fma(L, alpha, l_j);
- P.V per stream over two 16-dim column groups, the accumulator scaled by alpha first, with
  P (rounded to bf16) round-tripped through LDS as the A operand, chained as Triton's kWidth-4
  operand layout orders the 32 tokens over the four MFMA steps (k = 16 * (t // 2) + 4 * lane
  group + 2 * (t % 2) + {0, 1}).

The outputs are the three segment buffers ``reduce_segments`` combines, unchanged.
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
ROWS = 16  # query rows a program
TILE = 32  # K/V tokens a tile
HEAD = 128
LOG2E = 1.4426950216293335

# LDS, one flat BF16 array addressed by explicit offsets (bf16 units), 28.9 KB so that two
# workgroups fit a CU: with one, every LDS, barrier, exp and load latency of the serial chain a
# tile is was exposed on its SIMD.
K_STRIDE = 68  # a K row: 64 values + 4 pad; every Q.K^T B-operand read lands on its own bank
V_STRIDE = 36  # a V^T row (one stream position): 32 tokens + 4 pad; every P.V B-operand read too
P_STRIDE = 36  # a P row: the P.V A operand
K_HALF = TILE * K_STRIDE  # one 64-k stream of a tile's K
V_HALF = (HEAD // 2) * V_STRIDE  # one 64-dim stream of a tile's V^T
KBUF = 2 * K_HALF
K0 = 0  # K double-buffered: tile it in K0 + (it & 1) * KBUF
V_OFF = 2 * KBUF  # the tile's V^T, one buffer: staged once P.V has read the previous tile
Q_S0 = V_OFF  # Q is staged over the V^T buffer, read into registers, then overwritten
Q_S1 = Q_S0 + ROWS * 64
S_OFF = V_OFF + 2 * V_HALF  # fp32 [token half][row][col], row stride 17: tile it's scores,
# written at the end of iteration it - 1 from the accumulator Q.K^T produced then
S_PLANE = 2 * ROWS * 17  # in floats: twice as many bf16, the unit of the offsets below
P_OFF = S_OFF + 2 * S_PLANE
ALPHA_OFF = P_OFF + ROWS * P_STRIDE  # fp32[16]
TOTAL = ALPHA_OFF + 2 * ROWS


def _raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _fmax(a, b):
    return fx.Float32(arith.maximumf(_raw(a), _raw(b)))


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
    """Triton's ``tl.exp`` on this AMDGCN backend, instruction for instruction (the listing of a
    one-line Triton kernel): ``t = x * log2e``; ``low = -126.0 > t``; ``a = fma(x, log2e, 64.0
    if low else 0.0)``; ``v_exp_f32(a)``; ``ldexp(result, -64 if low else 0)``.  The nearbyint /
    range-reduction form of the MoE kernels is another lowering and differs by one ulp on most
    inputs."""
    x = fx.Float32(x)
    log2e = fx.Float32(LOG2E)
    low = fx.Float32(-126.0) > (x * log2e)
    a = _fma(x, log2e, _fsel(low, fx.Float32(64.0), fx.Float32(0.0)))
    e = _exp2(a)
    n = _isel(low, fx.Int32(-64), fx.Int32(0))
    return fx.Float32(llvm.inline_asm(T.f32, [_raw(e), _raw(n)], "v_ldexp_f32 $0, $1, $2", "=v,v,v"))


def _bf16(x):
    """fp32 -> bf16 rounded to nearest even, as ``.to(tl.bfloat16)`` lowers on this backend:
    bits + 0x7fff + the dropped half's low bit, keep the high half.  LLVM wraps that in a NaN
    test (a NaN keeps its payload with the quiet bit set); K, V and P are never NaN here, so
    the test is skipped.  The operands and P all take this rounding; truncating them moved
    segment maxima by up to 1e-2."""
    b = x.bitcast(fx.Int32)
    r = b + ((b >> fx.Int32(16)) & fx.Int32(1)) + fx.Int32(0x7FFF)
    return fx.BFloat16(arith.bitcast(T.bf16, arith.trunci(T.i16, (r >> fx.Int32(16)).ir_value())))


def _cdiv(a, b):
    return (a + b - 1) // b


@fx.struct
class _Smem:
    w: fx.Array[fx.BFloat16, TOTAL, 16]


def _attn(nseg, mode, qpk, q, q_stride0, q_stride1, num_qheads, kc, ks, ko, vc, vs, vo, bt, cu,
          sl, so, sm, se, scale, kc_blk, kc_slot, kc_head, ks_blk, ks_slot, ks_head, ko_blk,
          ko_slot, ko_head, vc_blk, vc_slot, vc_head, vs_blk, vs_slot, vs_head, vo_blk,
          vo_slot, vo_head, bt_stride, num_seqs):
    block_q = ROWS // qpk  # tokens a program
    f32x4 = T.vec(4, T.f32)
    i32x4 = T.vec(4, T.i32)
    perm = ir.Attribute.parse("#rocdl<mfma_perm_b none>")
    i32p = fx.PointerType.get(T.i32, 2, 4)

    def mfma(a, b, c):
        return fx.Vector(rocdl.mfma_f32_16x16x8bf16_(f32x4, a, b, c, 0, 0, perm))

    def pair(ptr, off):
        # a packed bf16 pair as an MFMA operand (vector<2xi16>)
        v = fx.Vector(llvm.load(T.vec(2, T.bf16), (ptr + off).llvm_ptr, alignment=4))
        return fx.Vector(arith.bitcast(T.vec(2, T.i16), v.ir_value()))

    def barrier():
        llvm.inline_asm(res=None, operands_=[], asm_string="s_waitcnt lgkmcnt(0)\ns_barrier",
                        constraints="~{memory}", has_side_effects=True)

    def ld_f32(ptr, off):
        # an fp32 word behind an i32 pointer: bit-cast it (fx.Float32(word) would convert)
        return fx.Float32((ptr + off).load().bitcast(fx.Float32))

    def ubyte_f32(word, b):
        return fx.Float32(llvm.inline_asm(T.f32, [_raw(word)], f"v_cvt_f32_ubyte{b} $0, $1", "=v,v"))

    def dq4(word, sc, os_, hi):
        """Four codes of a word (low or high nibbles) as bf16: fma(code, scale, offset * scale)."""
        w = (word >> fx.Int32(4)) & fx.Int32(0x0F0F0F0F) if hi else word & fx.Int32(0x0F0F0F0F)
        return fx.Vector.from_elements([_bf16(_fma(ubyte_f32(w, b), sc, os_)) for b in range(4)])

    lds = fx.SharedAllocator().allocate(_Smem).peek()
    s32 = fx.inttoptr(i32p, fx.ptrtoint(lds.w.ptr) + 2 * S_OFF)
    a32 = fx.inttoptr(i32p, fx.ptrtoint(lds.w.ptr) + 2 * ALPHA_OFF)
    tid = fx.Int32(fx.gpu.thread_id("x"))
    lane = tid & 63
    wave = tid >> 6
    lrow = lane & 15  # MFMA lane: the A row, the B column; in C, the column
    lh = lane >> 4  # MFMA lane: the k pair; in C, the row group 4 * lh .. +3
    target = fx.Int32(fx.gpu.block_id("x"))
    head = fx.Int32(fx.gpu.block_id("y"))
    segm = fx.Int32(fx.gpu.block_id("z"))
    neg_inf = fx.Float32(float("-inf"))
    zero = fx.Float32(0.0)
    one = fx.Float32(1.0)
    zero4 = fx.Vector.from_elements([zero] * 4)
    n_grp = wave & fx.Int32(1)  # this wavefront's token half in Q.K^T
    s_wave = wave >> fx.Int32(1)  # its dim stream in P.V
    dg0 = (wave & fx.Int32(1)) * fx.Int32(2)  # its first 16-dim column group in P.V

    # ---- the sequence: the largest whose first query block is not past this one
    seq = scf.ForOp(fx.Int32(0).ir_value(), num_seqs.ir_value(), fx.Int32(1).ir_value(),
                    [fx.Int32(0).ir_value()])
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
    tiles_per_seg = _cdiv(seq_len, fx.Int32(nseg * TILE))
    run = qlocal * fx.Int32(block_q) < qlen
    if nseg > 1:  # an empty segment stores nothing, as the Triton kernel returns
        run = run & (tiles_per_seg * fx.Int32(TILE) * segm < seq_len)
    body = scf.IfOp(_raw(run))
    with ir.InsertionPoint(body.then_block):
        last_block = (seq_len - fx.Int32(1)) // fx.Int32(128)
        span = context_len + qlocal * fx.Int32(block_q) + fx.Int32(block_q)  # last query + 1
        max_prefix = _isel(span < seq_len, span, seq_len)
        num_tiles = _cdiv(max_prefix, fx.Int32(TILE))
        lo = segm * tiles_per_seg
        hi = _isel(tiles_per_seg * (segm + fx.Int32(1)) < num_tiles, tiles_per_seg * (segm + fx.Int32(1)), num_tiles)
        first_pos = context_len + qlocal * fx.Int32(block_q)
        full_hi = hi - fx.Int32(1)
        full_hi = _isel(full_hi * fx.Int32(TILE) + fx.Int32(TILE) > max_prefix, full_hi, hi)
        safe_hi = _isel((first_pos + fx.Int32(1)) // fx.Int32(TILE) < full_hi,
                        (first_pos + fx.Int32(1)) // fx.Int32(TILE), full_hi)
        # Triton's tile sequence is three ranges: [lo, safe_hi) unmasked, [safe_hi, full_hi) with
        # the causal mask, then tile hi - 1 alone when it is partial.  The second range starts
        # at safe_hi, not at lo: an empty segment of a block whose first query sits inside the
        # last full tile still runs those tiles, and the reduce weights them twice.  Reproduced
        # as it is, so the segment buffers match tile for tile.
        n_safe = _imax(fx.Int32(0), safe_hi - lo)
        n_masked = _imax(fx.Int32(0), full_hi - safe_hi)
        n_iter = n_safe + n_masked + _isel(full_hi != hi, fx.Int32(1), fx.Int32(0))

        def tile_at(it):
            """The tile of iteration ``it`` in that sequence."""
            return _isel(it < n_safe, lo + it,
                         _isel(it < n_safe + n_masked, safe_hi + (it - n_safe), hi - fx.Int32(1)))

        # ---- Q as the two dim streams: one 16-byte piece a thread
        r = tid // fx.Int32(16)
        piece = tid - r * fx.Int32(16)
        qpos = qlocal * fx.Int32(block_q) + r // fx.Int32(qpk)
        piece_ok = (tid < fx.Int32(ROWS * 16)) & (qpos < qlen)
        load_q = scf.IfOp(_raw(piece_ok), results_=[T.vec(8, T.bf16)], has_else=True)
        with ir.InsertionPoint(load_q.then_block):
            qbase = q + fx.Int64(cur_start + qpos) * q_stride0 + fx.Int64(head * fx.Int32(qpk) + (r - (r // fx.Int32(qpk)) * fx.Int32(qpk))) * q_stride1 + fx.Int64(piece) * fx.Int64(8)
            scf.YieldOp([_raw(fx.Vector(llvm.load(T.vec(8, T.bf16), qbase.llvm_ptr, alignment=16)))])
        with ir.InsertionPoint(load_q.else_block):
            scf.YieldOp([_raw(fx.Vector.from_elements([fx.BFloat16(0.0)] * 8))])
        qv = fx.Vector(load_q.results[0])
        st = scf.IfOp(_raw(tid < fx.Int32(ROWS * 16)))
        with ir.InsertionPoint(st.then_block):
            llvm.store(fx.Vector.from_elements([qv[2 * k] for k in range(4)]),
                       (lds.w.ptr + Q_S0 + r * fx.Int32(64) + piece * fx.Int32(4)).llvm_ptr, alignment=8)
            llvm.store(fx.Vector.from_elements([qv[2 * k + 1] for k in range(4)]),
                       (lds.w.ptr + Q_S1 + r * fx.Int32(64) + piece * fx.Int32(4)).llvm_ptr, alignment=8)
            scf.YieldOp([])
        barrier()
        # each lane's Q.K^T A operand: the eight k pairs of its row, both dim streams, kept in
        # registers for the program's life (the staging area is the V^T buffer's)
        qa = [[pair(lds.w.ptr, Q_S0 + seg * ROWS * 64 + lrow * fx.Int32(64) + fx.Int32(8 * g) + fx.Int32(2) * lh)
               for g in range(8)] for seg in range(2)]
        barrier()  # every wavefront has read Q before the first tile's V^T overwrites it

        # ---- one thread fetches and dequantizes one (token, 32-dim group) of K or of V
        is_v = tid >= fx.Int32(128)
        is_k = tid < fx.Int32(128)
        tok = (tid & fx.Int32(127)) // fx.Int32(4)
        grp = tid & fx.Int32(3)

        u8p = fx.PointerType.get(T.i8, 1, 16)
        f16p = fx.PointerType.get(T.f16, 1, 2)

        def tile_clamped(it):
            """The tile of iteration ``it``, or the segment's last tile once ``it`` is past the
            end (loaded and dropped)."""
            return _imin(_imax(tile_at(it), fx.Int32(0)), hi - fx.Int32(1))

        def blk_index(j):
            """The cache block holding tile ``j``'s first token."""
            return _imin(j * fx.Int32(TILE) // fx.Int32(128), last_block)

        def load_blk(j):
            """The block table entry for tile ``j``: a dependent load the tile loads need, so it
            is issued an iteration ahead of them and carried in a register."""
            return fx.Int32((bt + fx.Int64(seq_idx) * bt_stride + fx.Int64(blk_index(j))).load())

        # The three byte addresses of a (token, group) in a block: ``base`` is the thread's part
        # (head, group, token), the strides are uniform (block, and a tile's 32 slots within a
        # block); the fp16 strides come as elements and are doubled here, once.
        def addr_parts(c_blk, c_slot, c_head, s_blk, s_slot, s_head, o_blk, o_slot, o_head):
            two = fx.Int64(2)  # the fp16 strides are elements: bytes are twice that
            return (fx.Int64(head) * c_head + fx.Int64(grp) * fx.Int64(16) + fx.Int64(tok) * c_slot, c_blk, 32 * c_slot,
                    two * (fx.Int64(head) * s_head + fx.Int64(grp) + fx.Int64(tok) * s_slot), two * s_blk, 64 * s_slot,
                    two * (fx.Int64(head) * o_head + fx.Int64(grp) + fx.Int64(tok) * o_slot), two * o_blk, 64 * o_slot)

        kp = addr_parts(kc_blk, kc_slot, kc_head, ks_blk, ks_slot, ks_head, ko_blk, ko_slot, ko_head)
        vp = addr_parts(vc_blk, vc_slot, vc_head, vs_blk, vs_slot, vs_head, vo_blk, vo_slot, vo_head)
        parts = tuple(_sel64(is_v, a, b) for a, b in zip(vp, kp))
        base_c, blk_c, step_c, base_s, blk_s, step_s, base_o, blk_o, step_o = parts
        base_c = base_c + _sel64(is_v, fx.Int64(fx.ptrtoint(vc)), fx.Int64(fx.ptrtoint(kc)))
        base_s = base_s + _sel64(is_v, fx.Int64(fx.ptrtoint(vs)), fx.Int64(fx.ptrtoint(ks)))
        base_o = base_o + _sel64(is_v, fx.Int64(fx.ptrtoint(vo)), fx.Int64(fx.ptrtoint(ko)))

        def fetch_tile(j, blk):
            """The raw codes, scale and offset of this thread's (token, group) in tile ``j``.
            Three unconditional loads from a valid slot (the callers clamp ``j`` into the
            segment): a conditional merge of loaded words makes the compiler wait for them on
            the spot, which cost ~1500 cycles a tile; nothing here waits, the consumer is
            iterations away, and the staging zeroes the tokens past the tile's valid ones."""
            tib = fx.Int64(j & fx.Int32(3))  # the tile's index within its block: its first slot is 32 * tib
            b64 = fx.Int64(blk)
            codes = fx.Vector(llvm.load(i32x4, fx.inttoptr(u8p, base_c + b64 * blk_c + tib * step_c).llvm_ptr, alignment=16))
            sc = fx.Float32(fx.Float16(llvm.load(T.f16, fx.inttoptr(f16p, base_s + b64 * blk_s + tib * step_s).llvm_ptr, alignment=2)))
            of = fx.Float32(fx.Float16(llvm.load(T.f16, fx.inttoptr(f16p, base_o + b64 * blk_o + tib * step_o).llvm_ptr, alignment=2)))
            return [codes, sc, of]

        def deq_input(words, sc, of, valid):
            """A token past the tile's valid ones stages zeros (the Triton kernel's masked loads)."""
            keep = _isel(valid, fx.Int32(-1), fx.Int32(0))
            words = words & fx.Vector.from_elements([keep] * 4)
            return words, _fsel(valid, sc, zero) * _fsel(valid, of, zero)

        def stage_k(kbuf, words, sc, of, valid):
            """Dequantize K by token into buffer ``kbuf`` (Q.K^T's B operand); the K threads."""
            words, os_ = deq_input(words, sc, of, valid)
            part = scf.IfOp(_raw(is_k))
            with ir.InsertionPoint(part.then_block):
                for s_ in range(2):
                    kbase = lds.w.ptr + kbuf + fx.Int32(s_ * K_HALF) + tok * fx.Int32(K_STRIDE) + fx.Int32(16) * grp
                    for w in range(4):
                        llvm.store(dq4(words[w], sc, os_, s_).ir_value(), (kbase + fx.Int32(4) * w).llvm_ptr, alignment=8)
                scf.YieldOp([])

        def stage_v(words, sc, of, valid):
            """Dequantize V^T by stream position into the single V buffer (P.V's); the V threads."""
            words, os_ = deq_input(words, sc, of, valid)
            part = scf.IfOp(_raw(is_v))
            with ir.InsertionPoint(part.then_block):
                for s_ in range(2):
                    vbase = lds.w.ptr + fx.Int32(V_OFF + s_ * V_HALF)
                    for w in range(4):
                        a = dq4(words[w], sc, os_, s_)  # stream s: dimension 2 p + s at position p
                        p0 = fx.Int32(16) * grp + fx.Int32(4) * w
                        for b in range(4):
                            (vbase + (p0 + fx.Int32(b)) * fx.Int32(V_STRIDE) + tok).store(a[b])
                scf.YieldOp([])

        # ---- Q.K^T of tile ``t`` from K buffer ``t & 1``: wavefront w (w < 2) takes token half w
        # over both dim streams, 16 chained MFMAs (the Triton kernel's dot(Q_s0, K_s0^T) then
        # dot(Q_s1, K_s1^T) onto it), the B operands all loaded first so the chain issues back to
        # back.  The scores stay in the accumulator for ``store_scores``.
        def qk_half(t, seg, acc_in):
            """One 8-step MFMA segment of tile ``t``'s Q.K^T on wavefronts 0 and 1 (token half
            ``wave``), continuing from ``acc_in``; the B operands are loaded first so the chain
            issues back to back."""
            kbuf_t = fx.Int32(K0) + (t & fx.Int32(1)) * fx.Int32(KBUF)
            part = scf.IfOp(_raw(wave < fx.Int32(2)), results_=[T.vec(4, T.f32)], has_else=True)
            with ir.InsertionPoint(part.then_block):
                bs = [pair(lds.w.ptr, kbuf_t + fx.Int32(seg * K_HALF) + (wave * fx.Int32(16) + lrow) * fx.Int32(K_STRIDE)
                           + fx.Int32(8 * g) + fx.Int32(2) * lh) for g in range(8)]
                accq = acc_in
                for g in range(8):
                    accq = mfma(qa[seg][g], bs[g], accq)
                scf.YieldOp([_raw(accq)])
            with ir.InsertionPoint(part.else_block):
                scf.YieldOp([_raw(acc_in)])
            return fx.Vector(part.results[0])

        def store_scores(accq):
            """The score plane, [token half = wave][row 4 * lh + i][column lrow]."""
            part = scf.IfOp(_raw(wave < fx.Int32(2)))
            with ir.InsertionPoint(part.then_block):
                for i in range(4):
                    (s32 + (wave * fx.Int32(ROWS) + fx.Int32(4) * lh + fx.Int32(i)) * fx.Int32(17) + lrow).store(accq[i])
                scf.YieldOp([])

        # ---- prologue: tiles 0 and 1 staged (K each in its buffer, V^T 0), tile 0's scores
        tc = [tile_clamped(fx.Int32(k)) for k in range(4)]
        blks = [load_blk(t) for t in tc]
        f0 = fetch_tile(tc[0], blks[0])
        v0 = tc[0] * fx.Int32(TILE) + tok < max_prefix
        stage_k(fx.Int32(K0), f0[0], f0[1], f0[2], v0)
        stage_v(f0[0], f0[1], f0[2], v0)
        f1 = fetch_tile(tc[1], blks[1])
        stage_k(fx.Int32(K0 + KBUF), f1[0], f1[1], f1[2], tc[1] * fx.Int32(TILE) + tok < max_prefix)
        f2 = fetch_tile(tc[2], blks[2])
        barrier()
        store_scores(qk_half(fx.Int32(0), 1, qk_half(fx.Int32(0), 0, zero4)))
        barrier()

        # carried: two accumulators, the running maximum and exp-sum of this lane's row (an
        # owner lane, lh == wave, owns row 4 * wave + lrow // 4; four lanes to a row), the two
        # register sets (tile it + 1, then tile it + 2) and the block table entry of tile it + 3
        loop = scf.ForOp(
            fx.Int32(0).ir_value(), n_iter.ir_value(), fx.Int32(1).ir_value(),
            [zero4.ir_value(), zero4.ir_value(), neg_inf.ir_value(), one.ir_value()]
            + [f1[0].ir_value(), f1[1].ir_value(), f1[2].ir_value()]
            + [f2[0].ir_value(), f2[1].ir_value(), f2[2].ir_value()]
            + [blks[3].ir_value()],
        )
        with ir.InsertionPoint(loop.body):
            it = fx.Int32(loop.induction_variable)
            j = tile_at(it)
            args = loop.inner_iter_args
            acc = [fx.Vector(args[0]), fx.Vector(args[1])]
            m1 = fx.Float32(args[2])
            l1 = fx.Float32(args[3])
            rset = []  # the two register sets: (codes, scale, offset) a thread
            for sidx in range(2):
                b = 4 + 3 * sidx
                rset.append((fx.Vector(args[b]), fx.Float32(args[b + 1]), fx.Float32(args[b + 2])))
            blk_cur = fx.Int32(args[10])

            # the tile three ahead goes into the register set that is free; its block table
            # entry was loaded last iteration, the one after is loaded now
            nf = fetch_tile(tile_clamped(it + fx.Int32(3)), blk_cur)
            blk_next = load_blk(tile_clamped(it + fx.Int32(4)))

            # ---- the next tile's scores and this tile's softmax, interleaved: the first Q.K^T
            # segment (a dependent 8-MFMA chain) runs under the softmax's score loads, mask and
            # row maximum (two lane exchanges), the second under nothing but the first's own
            # chain; the accumulator is kept until this tile's softmax and P.V are through with
            # the plane.  Q.K^T is the Triton kernel's one MFMA chain, dot(Q_s0, K_s0^T) then
            # dot(Q_s1, K_s1^T) accumulating onto it (the second ``tt.dot`` takes the first as
            # its accumulator).
            #
            # softmax_step, first half, on the wavefront's own four rows.  In Triton's layout a
            # lane holds eight columns of a row: {4c .. 4c + 3} of the first token half and
            # {16 + 4c .. 19 + 4c} of the second (c = 0 .. 3).  Owner lane (lh == wave),
            # i = lrow >> 2, c = lrow & 3 holds them for row 4 * wave + i.
            unsafe = it >= n_safe  # the causal mask on every tile past the unmasked range
            soft1 = scf.IfOp(_raw(lh == wave), results_=[T.f32] * 8 + [T.f32] * 8 + [T.f32, T.f32], has_else=True)
            with ir.InsertionPoint(soft1.then_block):
                i_row = lrow >> fx.Int32(2)
                c_col = lrow & fx.Int32(3)
                r = fx.Int32(4) * wave + i_row
                r_q = qlocal * fx.Int32(block_q) + r // fx.Int32(qpk)  # the row's query token
                qabs = context_len + r_q
                row_ok = r_q < qlen
                raw = []  # the unscaled scores: first token half's four columns, then the second's
                for half in range(2):
                    for jj in range(4):
                        raw.append(ld_f32(s32, (fx.Int32(half) * fx.Int32(ROWS) + r) * fx.Int32(17) + fx.Int32(4) * c_col + fx.Int32(jj)))
                rounded = [scale * v for v in raw]  # S = scale * (dot + dot): one rounding
                # the causal mask on the tiles that reach the block's first query position
                msk = scf.IfOp(_raw(unsafe), results_=[T.f32] * 8, has_else=True)
                with ir.InsertionPoint(msk.then_block):
                    vals = []
                    for jj in range(8):
                        tok_abs = j * fx.Int32(TILE) + fx.Int32(16) * (jj // 4) + fx.Int32(4) * c_col + fx.Int32(jj % 4)
                        vals.append(_fsel((tok_abs <= qabs) & row_ok, rounded[jj], neg_inf).ir_value())
                    scf.YieldOp(vals)
                with ir.InsertionPoint(msk.else_block):
                    scf.YieldOp([v.ir_value() for v in rounded])
                s_val = [fx.Float32(msk.results[k]) for k in range(8)]
                rmax = s_val[0]
                for jj in range(1, 8):
                    rmax = _fmax(rmax, s_val[jj])
                for o in (1, 2):  # the row's four column lanes
                    rmax = _fmax(rmax, _wave_read(rmax, lane ^ fx.Int32(o)))
                mn = _fmax(m1, rmax)  # the running maximum: P's and alpha's reference
                scf.YieldOp([v.ir_value() for v in s_val] + [v.ir_value() for v in raw] + [mn.ir_value(), rmax.ir_value()])
            with ir.InsertionPoint(soft1.else_block):
                scf.YieldOp([neg_inf.ir_value()] * 16 + [m1.ir_value(), m1.ir_value()])
            s_val = [fx.Float32(soft1.results[k]) for k in range(8)]
            raw = [fx.Float32(soft1.results[8 + k]) for k in range(8)]
            mn = fx.Float32(soft1.results[16])

            accq = qk_half(it + fx.Int32(1), 0, zero4)
            safe_m = _fsel(mn > neg_inf, mn, zero)
            alpha = _exp(m1 - safe_m)  # issued with the P exponentials, not after them

            # ---- softmax_step, second half: P, the row sum and L.  P's argument: the Triton
            # compiler contracts S - m into fma(scale, raw, -m) where no mask intervenes, and
            # subtracts m from the rounded S where one does.
            soft2 = scf.IfOp(_raw(lh == wave), results_=[T.f32, T.f32], has_else=True)
            with ir.InsertionPoint(soft2.then_block):
                i_row = lrow >> fx.Int32(2)
                c_col = lrow & fx.Int32(3)
                r = fx.Int32(4) * wave + i_row
                p = []
                for jj in range(8):
                    arg = scf.IfOp(_raw(unsafe), results_=[T.f32], has_else=True)
                    with ir.InsertionPoint(arg.then_block):
                        scf.YieldOp([(s_val[jj] - safe_m).ir_value()])
                    with ir.InsertionPoint(arg.else_block):
                        scf.YieldOp([_fma(scale, raw[jj], -safe_m).ir_value()])
                    p.append(_exp(fx.Float32(arg.results[0])))
                w_part = (p[0] + p[1]) + (p[2] + p[3])
                w_part = w_part + ((p[4] + p[5]) + (p[6] + p[7]))
                # l_j = (W_c + W_c^2) + (W_c^1 + W_c^3): exchange with lane ^ 2, then with lane ^ 1
                t = w_part + _wave_read(w_part, lane ^ fx.Int32(2))
                l_j = t + _wave_read(t, lane ^ fx.Int32(1))
                l_new = _fma(l1, alpha, l_j)
                for jj in range(8):
                    (lds.w.ptr + P_OFF + r * fx.Int32(P_STRIDE) + fx.Int32(16) * (jj // 4) + fx.Int32(4) * c_col + fx.Int32(jj % 4)).store(_bf16(p[jj]))
                (a32 + r).store(alpha)
                scf.YieldOp([l_new.ir_value(), mn.ir_value()])
            with ir.InsertionPoint(soft2.else_block):
                scf.YieldOp([l1.ir_value(), m1.ir_value()])

            # the second Q.K^T segment continues the chain under the softmax's tail
            accq = qk_half(it + fx.Int32(1), 1, accq)
            soft = soft2
            l1 = fx.Float32(soft.results[0])
            m1 = fx.Float32(soft.results[1])
            barrier()

            # ---- P.V: this wavefront's stream over two 16-dim column groups; acc *= alpha
            al = [ld_f32(a32, fx.Int32(4) * lh + fx.Int32(i)) for i in range(4)]
            acc = [fx.Vector.from_elements([acc[c_][i] * al[i] for i in range(4)]) for c_ in range(2)]
            # Triton's P.V operands carry a kWidth-4 layout (four consecutive k a lane, emulated on
            # the 16x16x8 instruction): step t sums k = 16 * (t // 2) + 4 * lh + 2 * (t % 2) + {0, 1}
            # over the lane groups lh, i.e. {0, 1, 4, 5, ..}, {2, 3, 6, 7, ..}, then the same past
            # 16.  Four consecutive octets are another chain and differ by one ulp on ~6% of outputs.
            for t in range(4):
                k0 = fx.Int32(16) * (t // 2) + fx.Int32(4) * lh + fx.Int32(2) * (t % 2)
                a = pair(lds.w.ptr, fx.Int32(P_OFF) + lrow * fx.Int32(P_STRIDE) + k0)
                for c_ in range(2):
                    col = (dg0 + fx.Int32(c_)) * fx.Int32(16) + lrow
                    b = pair(lds.w.ptr, fx.Int32(V_OFF) + s_wave * fx.Int32(V_HALF) + col * fx.Int32(V_STRIDE) + k0)
                    acc[c_] = mfma(a, b, acc[c_])
            barrier()

            # ---- the next tile's scores over this one's, then the staging, thread group by thread
            # group: the V threads the next tile's V^T over the one this P.V has read, the K
            # threads the tile after's K over the one Q.K^T read last iteration (the free half
            # of the double buffer)
            store_scores(accq)
            stv = scf.IfOp(_raw((it + fx.Int32(1) < n_iter) & is_v))
            with ir.InsertionPoint(stv.then_block):
                stage_v(rset[0][0], rset[0][1], rset[0][2], tile_at(it + fx.Int32(1)) * fx.Int32(TILE) + tok < max_prefix)
                scf.YieldOp([])
            stk = scf.IfOp(_raw((it + fx.Int32(2) < n_iter) & is_k))
            with ir.InsertionPoint(stk.then_block):
                stage_k(fx.Int32(K0) + (it & fx.Int32(1)) * fx.Int32(KBUF),
                        rset[1][0], rset[1][1], rset[1][2], tile_at(it + fx.Int32(2)) * fx.Int32(TILE) + tok < max_prefix)
                scf.YieldOp([])
            barrier()
            scf.YieldOp([_raw(acc[0]), _raw(acc[1]), m1.ir_value(), l1.ir_value()]  # m, then l
                        + [_raw(rset[1][0]), rset[1][1].ir_value(), rset[1][2].ir_value()]
                        + [_raw(nf[0]), nf[1].ir_value(), nf[2].ir_value()]
                        + [blk_next.ir_value()])
        acc = [fx.Vector(loop.results[0]), fx.Vector(loop.results[1])]
        m1 = fx.Float32(loop.results[2])
        l1 = fx.Float32(loop.results[3])

        # ---- segment outputs: the even/odd dim streams from the wavefronts that hold them,
        # the running maximum and exp-sum from the owner lanes (one store a row)
        r_q = qlocal * fx.Int32(block_q) + (fx.Int32(4) * lh) // fx.Int32(qpk)
        stw = scf.IfOp(_raw(r_q < qlen))
        with ir.InsertionPoint(stw.then_block):
            tok_i = cur_start + r_q
            for i in range(4):
                row = fx.Int32(4) * lh + fx.Int32(i)
                hidx = head * fx.Int32(qpk) + row - (row // fx.Int32(qpk)) * fx.Int32(qpk)
                obase = so + fx.Int64(tok_i) * fx.Int64(num_qheads * nseg * HEAD) + fx.Int64(hidx) * fx.Int64(nseg * HEAD) + fx.Int64(segm) * fx.Int64(HEAD)
                for c in range(2):
                    dim = fx.Int32(2) * ((dg0 + fx.Int32(c)) * fx.Int32(16) + lrow) + s_wave
                    (obase + fx.Int64(dim)).store(acc[c][i])
            scf.YieldOp([])
        row_q = qlocal * fx.Int32(block_q) + (fx.Int32(4) * wave + (lrow >> fx.Int32(2))) // fx.Int32(qpk)
        scal = scf.IfOp(_raw((lh == wave) & ((lrow & fx.Int32(3)) == fx.Int32(0)) & (row_q < qlen)))  # not a padding row
        with ir.InsertionPoint(scal.then_block):
            row = fx.Int32(4) * wave + (lrow >> fx.Int32(2))
            tok_w = cur_start + qlocal * fx.Int32(block_q) + row // fx.Int32(qpk)
            hidx_w = head * fx.Int32(qpk) + row - (row // fx.Int32(qpk)) * fx.Int32(qpk)
            (sm + fx.Int64(tok_w) * fx.Int64(num_qheads * nseg) + fx.Int64(hidx_w) * fx.Int64(nseg) + fx.Int64(segm)).store(m1)
            (se + fx.Int64(tok_w) * fx.Int64(num_qheads * nseg) + fx.Int64(hidx_w) * fx.Int64(nseg) + fx.Int64(segm)).store(l1)
            scf.YieldOp([])
        scf.YieldOp([])


KERNEL_ARGS = ['q', 'q_stride0', 'q_stride1', 'num_qheads', 'kc', 'ks', 'ko', 'vc', 'vs', 'vo', 'bt', 'cu', 'sl', 'so', 'sm', 'se', 'scale', 'kc_blk', 'kc_slot', 'kc_head', 'ks_blk', 'ks_slot', 'ks_head', 'ko_blk', 'ko_slot', 'ko_head', 'vc_blk', 'vc_slot', 'vc_head', 'vs_blk', 'vs_slot', 'vs_head', 'vo_blk', 'vo_slot', 'vo_head', 'bt_stride', 'num_seqs']


@cache
def _kernel(nseg, qpk, mode=0):
    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def attn(
        q: fx.Pointer, q_stride0: fx.Int64, q_stride1: fx.Int64, num_qheads: fx.Int32, kc: fx.Pointer,
        ks: fx.Pointer, ko: fx.Pointer, vc: fx.Pointer, vs: fx.Pointer, vo: fx.Pointer, bt: fx.Pointer,
        cu: fx.Pointer, sl: fx.Pointer, so: fx.Pointer, sm: fx.Pointer, se: fx.Pointer, scale: fx.Float32,
        kc_blk: fx.Int64, kc_slot: fx.Int64, kc_head: fx.Int64, ks_blk: fx.Int64, ks_slot: fx.Int64,
        ks_head: fx.Int64, ko_blk: fx.Int64, ko_slot: fx.Int64, ko_head: fx.Int64, vc_blk: fx.Int64,
        vc_slot: fx.Int64, vc_head: fx.Int64, vs_blk: fx.Int64, vs_slot: fx.Int64, vs_head: fx.Int64,
        vo_blk: fx.Int64, vo_slot: fx.Int64, vo_head: fx.Int64, bt_stride: fx.Int64, num_seqs: fx.Int32,
    ):
        _attn(nseg, mode, qpk, q, q_stride0, q_stride1, num_qheads, kc, ks, ko, vc, vs, vo, bt, cu, sl, so, sm, se, scale, kc_blk, kc_slot, kc_head, ks_blk, ks_slot, ks_head, ko_blk, ko_slot, ko_head, vc_blk, vc_slot, vc_head, vs_blk, vs_slot, vs_head, vo_blk, vo_slot, vo_head, bt_stride, num_seqs)

    @flyc.jit
    def launch(
        q: fx.Pointer, q_stride0: fx.Int64, q_stride1: fx.Int64, num_qheads: fx.Int32, kc: fx.Pointer,
        ks: fx.Pointer, ko: fx.Pointer, vc: fx.Pointer, vs: fx.Pointer, vo: fx.Pointer, bt: fx.Pointer,
        cu: fx.Pointer, sl: fx.Pointer, so: fx.Pointer, sm: fx.Pointer, se: fx.Pointer, scale: fx.Float32,
        kc_blk: fx.Int64, kc_slot: fx.Int64, kc_head: fx.Int64, ks_blk: fx.Int64, ks_slot: fx.Int64,
        ks_head: fx.Int64, ko_blk: fx.Int64, ko_slot: fx.Int64, ko_head: fx.Int64, vc_blk: fx.Int64,
        vc_slot: fx.Int64, vc_head: fx.Int64, vs_blk: fx.Int64, vs_slot: fx.Int64, vs_head: fx.Int64,
        vo_blk: fx.Int64, vo_slot: fx.Int64, vo_head: fx.Int64, bt_stride: fx.Int64, num_seqs: fx.Int32,
        grid_x: fx.Int32,
        num_kv_heads: fx.Int32,
        stream: fx.Stream,
    ):
        attn(
            q, q_stride0, q_stride1, num_qheads, kc, ks, ko, vc, vs, vo, bt, cu, sl, so, sm, se, scale, kc_blk,
            kc_slot, kc_head, ks_blk, ks_slot, ks_head, ko_blk, ko_slot, ko_head, vc_blk, vc_slot, vc_head, vs_blk,
            vs_slot, vs_head, vo_blk, vo_slot, vo_head, bt_stride, num_seqs,
        ).launch(grid=(grid_x, num_kv_heads, nseg), block=(THREADS, 1, 1), stream=stream)

    return launch


def q4_attn_segments(
    q, k_codes, k_scales, k_offsets, v_codes, v_scales, v_offsets, block_table, cu_seqlens_q,
    seqused_k, segm_output, segm_max, segm_expsum, softmax_scale, mode=0,
):
    """The decode/verify path: 16 rows a program (two tokens at GQA 8, four at GQA 4), 32-token tiles,
    one segment a program.  Writes the three segment buffers that ``reduce_segments`` combines.

    ``mode`` bits are compile-time diagnostics, not modes to serve with."""
    nseg = segm_max.shape[2]
    num_qheads, num_kv_heads = q.shape[1], v_codes.shape[2]
    qpk = num_qheads // num_kv_heads
    block_q = ROWS // qpk
    # query lengths may be ragged: a sequence's first block is cu[i] // block_q + i, its last
    # query token's block qlocal * block_q < qlen, as the Triton kernel maps them, so no block
    # straddles two sequences and the grid q.shape[0] // block_q + num_seqs covers them all
    if num_qheads != qpk * num_kv_heads or ROWS % qpk or qpk & (qpk - 1):
        raise ValueError("need a power-of-two query heads per K/V head dividing 16 rows")
    if segm_max.shape[1] != num_qheads or segm_output.shape[1] != num_qheads:
        raise ValueError("segment buffers must have one entry a query head")
    for t, want in ((q, torch.bfloat16), (k_codes, torch.uint8), (v_codes, torch.uint8),
                    (k_scales, torch.float16), (k_offsets, torch.float16), (v_scales, torch.float16),
                    (v_offsets, torch.float16), (block_table, torch.int32), (cu_seqlens_q, torch.int32),
                    (seqused_k, torch.int32), (segm_output, torch.float32), (segm_max, torch.float32),
                    (segm_expsum, torch.float32)):
        if t.dtype != want:
            raise ValueError(f"expected {want}, got {t.dtype}")
    num_seqs = len(seqused_k)

    def ptr(t, ty, al=16):
        return flyc.from_c_void_p(ty, t.data_ptr(), assumed_align=al)

    args = dict(
        q=ptr(q, fx.BFloat16, 8), q_stride0=q.stride(0), q_stride1=q.stride(1), num_qheads=num_qheads,
        kc=ptr(k_codes, fx.Uint8), ks=ptr(k_scales, fx.Float16, 8), ko=ptr(k_offsets, fx.Float16, 8),
        vc=ptr(v_codes, fx.Uint8), vs=ptr(v_scales, fx.Float16, 8), vo=ptr(v_offsets, fx.Float16, 8),
        bt=ptr(block_table, fx.Int32, 4), cu=ptr(cu_seqlens_q, fx.Int32, 4), sl=ptr(seqused_k, fx.Int32, 4),
        so=ptr(segm_output, fx.Float32), sm=ptr(segm_max, fx.Float32, 4), se=ptr(segm_expsum, fx.Float32, 4),
        scale=softmax_scale,
        kc_blk=k_codes.stride(0), kc_slot=k_codes.stride(1), kc_head=k_codes.stride(2),
        ks_blk=k_scales.stride(0), ks_slot=k_scales.stride(1), ks_head=k_scales.stride(2),
        ko_blk=k_offsets.stride(0), ko_slot=k_offsets.stride(1), ko_head=k_offsets.stride(2),
        vc_blk=v_codes.stride(0), vc_slot=v_codes.stride(1), vc_head=v_codes.stride(2),
        vs_blk=v_scales.stride(0), vs_slot=v_scales.stride(1), vs_head=v_scales.stride(2),
        vo_blk=v_offsets.stride(0), vo_slot=v_offsets.stride(1), vo_head=v_offsets.stride(2),
        bt_stride=block_table.stride(0), num_seqs=num_seqs,
        grid_x=q.shape[0] // block_q + num_seqs, num_kv_heads=num_kv_heads,
        stream=fx.Stream(torch.cuda.current_stream(q.device)),
    )
    _run_compiled(_kernel(nseg, qpk, mode), *[args[n] for n in KERNEL_ARGS + ["grid_x", "num_kv_heads", "stream"]])
