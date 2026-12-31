# SPDX-License-Identifier: Apache-2.0
"""Grouped MXFP4 expert projection for gfx908 (FlyDSL).

One 256-thread block owns a 64-row dispatch bucket and 64 output columns:
four 64-lane waves each own a 16-column MFMA tile, and all four 16-row
slices of the bucket stay resident in four independent accumulator chains.
Each 64-K activation and weight tile is staged in bank-spread LDS layout;
lane groups split the two 32-K weight blocks and each 32-K block's two
8-byte payload halves, so every weight byte is decoded once per 64-K stage
and reused across the four slices. The 18 KiB shared-memory footprint keeps
three workgroups resident on a CDNA1 CU.

Out-of-window E8M0 exponents (outside [114, 140]) are zeroed for the F16
MFMA and replayed exactly in F32 in the reference mask order: block groups
0..3, ascending 128-K stage within each group, each block dot accumulated
as 16 sequential `v_dot2_f32_f16` pair sums. Replay packs all outlier columns
of a workgroup across the four SIMD waves, with one output row per lane and
LDS accumulators, so sparse outlier columns share wave bodies while active
columns stay spread across SIMDs.

The kernel implements the grouped linear dispatch contract of Loom's
`@llm.ffn.grouped_generic.launch_large` (MXFP4 tag 39, kind 0/5):
`count[0]`, `minimum`, `clip` and `occupied[0]` select the workgroup grid
and the row/tile maps; `factors[src, 1]` restores each output row.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, rocdl, scf
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from .tensor_shim import _run_compiled

THREADS = 256
ROW_STRIDE = 68  # f16 per row of a 64-K activation tile (8-byte aligned)
COL_STRIDE = 34  # i32 words per output column in a 64-K weight tile
ACT_WORDS = 64 * ROW_STRIDE // 2
WEIGHT_WORDS = 64 * COL_STRIDE
MS_WORD = ACT_WORDS + WEIGHT_WORDS
INV_WORD = MS_WORD + 64
RFLAG_WORD = INV_WORD + 64
RCOUNT_WORD = RFLAG_WORD + 4
RLIST_WORD = RCOUNT_WORD + 1
RLIST_TEMP = 0
RMASK_WORD = 4096
TOTAL_WORDS = 4544

T_LO = 0x42403C00
T_HI = 0x4A484644


def _raw(value):
    return value.ir_value() if hasattr(value, "ir_value") else value


def _val(value):
    if hasattr(value, "ir_value"):
        return value.ir_value()
    if isinstance(value, int):
        return fx.Int32(value).ir_value()
    return value


def _shl(a, b):
    return fx.Int32(arith.shli(_val(a), _val(b)))


def _shr(a, b):
    return fx.Int32(arith.shrui(_val(a), _val(b)))


def _sar(a, b):
    return fx.Int32(arith.shrsi(_val(a), _val(b)))


def _xor(a, b):
    return fx.Int32(arith.xori(_val(a), _val(b)))


def _perm(hi, lo, sel):
    return fx.Int32(
        fx.rocdl.perm_b32(
            fx.Int32(hi).ir_value(),
            fx.Int32(lo).ir_value(),
            _raw(sel),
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


def _barrier():
    llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string="s_waitcnt lgkmcnt(0)\ns_barrier",
        constraints="~{memory}",
        has_side_effects=True,
    )


def _wave_or(value, lane):
    v = fx.Int32(value)
    for bit in range_constexpr(4):
        src = fx.Int32(arith.xori(_raw(lane), fx.Int32(1 << bit).ir_value()))
        addr = (src * fx.Int32(4)).ir_value()
        v = v | fx.Int32(fx.rocdl.ds_bpermute(T.i32, addr, v.ir_value()))
    return v


def _four_nibbles(nib, scale_word):
    """Decode four E2M1 nibbles into two packed f16 pairs of words."""
    sel = nib & fx.Int32(0x07070707)
    mags = _perm(T_HI, T_LO, sel)
    y = mags + fx.Int32(0x7F7F7F7F)
    sign = (_shl(nib, fx.Int32(4)) & fx.Int32(0x80808080)) & (y & fx.Int32(0x80808080))
    out = mags | sign
    w0 = (_shl(out, fx.Int32(8)) & fx.Int32(0x0000FF00)) | (
        _shl(out, fx.Int32(16)) & fx.Int32(0xFF000000)
    )
    w1 = (_shr(out, fx.Int32(8)) & fx.Int32(0x0000FF00)) | (out & fx.Int32(0xFF000000))
    if scale_word is not None:
        w0 = _pk_mul_f16(w0, scale_word)
        w1 = _pk_mul_f16(w1, scale_word)
    return w0, w1


def _decode_words(payload_words, scale_word):
    """16 payload bytes (4 i32 words) -> 16 packed f16 words in K order."""
    out = [None] * 16
    for j in range(4):
        word = fx.Int32(payload_words[j])
        low = _four_nibbles(word & fx.Int32(0x0F0F0F0F), scale_word)
        high = _four_nibbles(_shr(word, fx.Int32(4)) & fx.Int32(0x0F0F0F0F), scale_word)
        out[2 * j] = low[0]
        out[2 * j + 1] = low[1]
        out[8 + 2 * j] = high[0]
        out[8 + 2 * j + 1] = high[1]
    return out


def _decode_half_words(payload_words, scale_word):
    """Eight payload bytes (2 i32 words) -> eight packed f16 words."""
    out = [None] * 8
    for j in range(2):
        word = fx.Int32(payload_words[j])
        low = _four_nibbles(word & fx.Int32(0x0F0F0F0F), scale_word)
        high = _four_nibbles(_shr(word, fx.Int32(4)) & fx.Int32(0x0F0F0F0F), scale_word)
        out[2 * j] = low[0]
        out[2 * j + 1] = low[1]
        out[4 + 2 * j] = high[0]
        out[4 + 2 * j + 1] = high[1]
    return out


def _dot2(a_word, b_word, zero_f):
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [_raw(a_word), _raw(b_word), _raw(zero_f)],
            "v_dot2_f32_f16 $0, $1, $2, $3",
            "=v,v,v,v",
        )
    )


def _load_codes(weight, origin):
    """Decode one lossless-replay MXFP4 block into 16 code words + scale."""
    e_raw = llvm.load(T.i8, (weight + origin).llvm_ptr, alignment=1)
    e = fx.Int32(arith.extui(T.i32, _raw(e_raw)))
    e_low = e < fx.Int32(2)
    tiny = _shl(fx.Int32(2097152), e)
    normal_bits = _shl(e - fx.Int32(1), fx.Int32(23))
    sbits = e_low.select(tiny, normal_bits)
    scale_d = fx.Float32(sbits.bitcast(fx.Float32))
    payload_raw = llvm.load(
        T.vec(4, T.i32),
        (weight + origin + fx.Int64(1)).llvm_ptr,
        alignment=1,
    )
    codes = _decode_words(fx.Vector(payload_raw), None)
    return codes, scale_d


def _body(
    count,
    occupied,
    tiles,
    map_,
    x,
    factors,
    weight,
    out,
    kind,
    G,
    M,
    K,
    N,
    X,
    Tlen,
    minimum,
    clip,
):
    sm = fx.SharedAllocator().allocate(_Smem).peek()
    tid = fx.Int32(fx.gpu.thread_id("x"))
    lane = tid & fx.Int32(63)
    wave = _shr(tid, fx.Int32(6))
    lane_group = _shr(lane, fx.Int32(4))
    lane_col = lane & fx.Int32(15)
    gx = fx.Int32(fx.gpu.block_id("x"))
    gy = fx.Int32(fx.gpu.block_id("y"))
    bucket = gy * fx.Int32(64)
    col = gx * fx.Int32(64) + wave * fx.Int32(16) + lane_col
    col_local = wave * fx.Int32(16) + lane_col
    zero = fx.Int32(0)
    one = fx.Int32(1)
    inside_col = col < N
    safe_col = inside_col.select(col, zero)

    active_count = fx.Int32(llvm.load(T.i32, count.llvm_ptr, alignment=4))
    enough = (active_count >= zero) & (active_count <= M) & (active_count >= minimum)
    selected = (minimum == zero).select(one, enough.select(one, zero))
    selected_path = selected != zero
    use_occupied = (clip != zero) & selected_path
    used = fx.Int32(llvm.load(T.i32, occupied.llvm_ptr, alignment=4))
    used = use_occupied.select(used, fx.Int32(-1))
    valid_used = (used >= zero) & (used <= G)
    dispatch_rows = valid_used.select(used, G)
    expert = fx.Int32(llvm.load(T.i32, (tiles + gy).llvm_ptr, alignment=4))
    active_wg = (
        selected_path & (bucket < dispatch_rows) & (expert >= zero) & (expert < X)
    )

    wg = scf.IfOp(_raw(active_wg))
    with ir.InsertionPoint(wg.then_block):
        meta = scf.IfOp(_raw(tid < fx.Int32(64)))
        with ir.InsertionPoint(meta.then_block):
            row = tid
            gid = fx.Int32(
                llvm.load(T.i32, (map_ + bucket + row).llvm_ptr, alignment=4)
            )
            limit = M * Tlen
            row_ok = (gid >= zero) & (gid < limit)
            is_token = kind == fx.Int32(5)
            token_row = gid // Tlen
            src0 = is_token.select(token_row, bucket + row)
            src = row_ok.select(src0, zero)
            fac_off = src * fx.Int32(2) + one
            inv0 = fx.Float32(
                llvm.load(T.f32, (factors + fac_off).llvm_ptr, alignment=4)
            )
            inv = row_ok.select(inv0, fx.Float32(1.0))
            present = gid >= zero
            present_bit = present.select(one, zero)
            valid_bit = _shl(row_ok.select(one, zero), one)
            packed = _shl(src, fx.Int32(16)) | present_bit | valid_bit
            llvm.store(
                packed.ir_value(),
                (sm.words.ptr + MS_WORD + row).llvm_ptr,
                alignment=4,
            )
            llvm.store(
                _raw(inv),
                (sm.words.ptr + INV_WORD + row).llvm_ptr,
                alignment=4,
            )
            scf.YieldOp([])
        _barrier()

        zero_f = fx.Float32(0.0)
        zero4 = fx.Vector.from_elements([zero_f] * 4)
        sub = lane_group & one
        byte_half = _shr(lane_group, fx.Int32(1))
        row0 = _shr(tid, fx.Int32(3))
        chunk = tid & fx.Int32(7)
        src_p0 = fx.Int32(
            llvm.load(
                T.i32,
                (sm.words.ptr + MS_WORD + row0).llvm_ptr,
                alignment=4,
            )
        )
        src_p1 = fx.Int32(
            llvm.load(
                T.i32,
                (sm.words.ptr + MS_WORD + row0 + fx.Int32(32)).llvm_ptr,
                alignment=4,
            )
        )
        src_r0 = _shr(src_p0, fx.Int32(16))
        src_r1 = _shr(src_p1, fx.Int32(16))
        chunk8 = _shl(chunk, fx.Int32(3))
        xbase0 = fx.Int64(src_r0) * fx.Int64(K) + fx.Int64(chunk8)
        xbase1 = fx.Int64(src_r1) * fx.Int64(K) + fx.Int64(chunk8)
        astore0 = row0 * fx.Int32(ROW_STRIDE // 2) + chunk * fx.Int32(4)
        astore1 = astore0 + fx.Int32(32 * (ROW_STRIDE // 2))
        blocks = _shr(K, fx.Int32(5))
        row64 = fx.Int64(expert) * fx.Int64(N) + fx.Int64(safe_col)
        wrow = row64 * fx.Int64(blocks) * fx.Int64(17)
        wbase0 = wrow + fx.Int64(sub) * fx.Int64(17)
        payload_shift = fx.Int64(1) + fx.Int64(byte_half) * fx.Int64(8)
        w_lds_base = (
            fx.Int32(ACT_WORDS)
            + col_local * fx.Int32(COL_STRIDE)
            + sub * fx.Int32(16)
            + byte_half * fx.Int32(4)
        )
        last_panel = K - fx.Int32(64)

        def load_panel(panel_value):
            p64 = fx.Int64(panel_value)
            la0 = llvm.load(
                T.vec(8, T.f16),
                (x + xbase0 + p64).llvm_ptr,
                alignment=16,
            )
            la1 = llvm.load(
                T.vec(8, T.f16),
                (x + xbase1 + p64).llvm_ptr,
                alignment=16,
            )
            lwb = wbase0 + fx.Int64(_shr(panel_value, fx.Int32(5))) * fx.Int64(17)
            lw = llvm.load(
                T.vec(2, T.i32),
                (weight + lwb + payload_shift).llvm_ptr,
                alignment=1,
            )
            le = llvm.load(T.i8, (weight + lwb).llvm_ptr, alignment=1)
            return la0, la1, lw, le

        launch_a0, launch_a1, launch_aw, launch_ae = load_panel(zero)
        panel64 = fx.Int32(64)
        launch_b0, launch_b1, launch_bw, launch_be = load_panel(panel64)

        def emit_half(
            accs,
            mask_a,
            mask_b,
            cur_a0,
            cur_a1,
            cur_w,
            cur_e,
            panel_value,
            stage_value,
            even,
        ):
            llvm.store(
                cur_a0,
                (sm.words.ptr + astore0).llvm_ptr,
                alignment=8,
            )
            llvm.store(
                cur_a1,
                (sm.words.ptr + astore1).llvm_ptr,
                alignment=8,
            )
            e = fx.Int32(arith.extui(T.i32, cur_e))
            normal = (e >= fx.Int32(114)) & (e <= fx.Int32(140))
            lost = (normal == 0) & inside_col
            scale_u = _shl(e - fx.Int32(113), fx.Int32(10)) & fx.Int32(0xFFFF)
            scale_u = normal.select(scale_u, zero)
            scale_word = scale_u | _shl(scale_u, fx.Int32(16))
            words = _decode_half_words(fx.Vector(cur_w), scale_word)
            for j in range_constexpr(2):
                lo_v = fx.Vector.from_elements([words[2 * j], words[2 * j + 1]])
                llvm.store(
                    lo_v.ir_value(),
                    (sm.words.ptr + w_lds_base + fx.Int32(2 * j)).llvm_ptr,
                    alignment=8,
                )
                hi_v = fx.Vector.from_elements([words[4 + 2 * j], words[4 + 2 * j + 1]])
                llvm.store(
                    hi_v.ir_value(),
                    (sm.words.ptr + w_lds_base + fx.Int32(8 + 2 * j)).llvm_ptr,
                    alignment=8,
                )
            bit = _shl(one, stage_value)
            lost_bit = arith.select(_raw(lost), _raw(bit), _raw(zero))
            if even:
                mask_a = mask_a | lost_bit
            else:
                mask_b = mask_b | lost_bit
            next_panel = fx.Int32(
                arith.minsi(_val(panel_value + fx.Int32(128)), _val(last_panel))
            )
            next_a0, next_a1, next_w, next_e = load_panel(next_panel)
            _barrier()
            perm = ir.Attribute.parse("#rocdl<mfma_perm_b none>")
            for p in range_constexpr(4):
                b_word = (
                    fx.Int32(ACT_WORDS)
                    + col_local * fx.Int32(COL_STRIDE)
                    + fx.Int32(p * 8)
                    + lane_group * fx.Int32(2)
                )
                b_vec = fx.Vector(
                    llvm.load(
                        T.vec(4, T.f16),
                        (sm.words.ptr + b_word).llvm_ptr,
                        alignment=8,
                    )
                )
                for s in range_constexpr(4):
                    a_word = (
                        (fx.Int32(s * 16) + lane_col) * fx.Int32(ROW_STRIDE // 2)
                        + fx.Int32(p * 8)
                        + lane_group * fx.Int32(2)
                    )
                    a_vec = fx.Vector(
                        llvm.load(
                            T.vec(4, T.f16),
                            (sm.words.ptr + a_word).llvm_ptr,
                            alignment=8,
                        )
                    )
                    accs[s] = fx.Vector(
                        rocdl.mfma_f32_16x16x16f16_(
                            T.vec(4, T.f32),
                            a_vec.ir_value(),
                            b_vec.ir_value(),
                            accs[s].ir_value(),
                            0,
                            0,
                            perm,
                        )
                    )
            _barrier()
            return accs, mask_a, mask_b, next_a0, next_a1, next_w, next_e

        init = (
            [zero4.ir_value() for _ in range(4)]
            + [zero.ir_value(), zero.ir_value()]
            + [launch_a0, launch_a1, launch_aw, launch_ae]
            + [launch_b0, launch_b1, launch_bw, launch_be]
        )
        kloop = scf.ForOp(
            zero.ir_value(),
            K.ir_value(),
            fx.Int32(128).ir_value(),
            init,
        )
        with ir.InsertionPoint(kloop.body):
            panel = fx.Int32(kloop.induction_variable)
            args = kloop.inner_iter_args
            accs = [fx.Vector(args[s]) for s in range_constexpr(4)]
            mask_a = fx.Int32(args[4])
            mask_b = fx.Int32(args[5])
            cur_a0 = args[6]
            cur_a1 = args[7]
            cur_aw = args[8]
            cur_ae = args[9]
            cur_b0 = args[10]
            cur_b1 = args[11]
            cur_bw = args[12]
            cur_be = args[13]
            stage = _shr(panel, fx.Int32(7))
            accs, mask_a, mask_b, na0, na1, naw, nae = emit_half(
                accs,
                mask_a,
                mask_b,
                cur_a0,
                cur_a1,
                cur_aw,
                cur_ae,
                panel,
                stage,
                True,
            )
            accs, mask_a, mask_b, nb0, nb1, nbw, nbe = emit_half(
                accs,
                mask_a,
                mask_b,
                cur_b0,
                cur_b1,
                cur_bw,
                cur_be,
                panel + panel64,
                stage,
                False,
            )
            scf.YieldOp(
                [accs[s].ir_value() for s in range_constexpr(4)]
                + [mask_a.ir_value(), mask_b.ir_value()]
                + [na0, na1, naw, nae, nb0, nb1, nbw, nbe]
            )

        kres = kloop.results
        accs = [fx.Vector(kres[s]) for s in range_constexpr(4)]
        mask_a = fx.Int32(kres[4])
        mask_b = fx.Int32(kres[5])
        lc4 = (lane_col * fx.Int32(4)).ir_value()
        lc_hi4 = ((lane_col + fx.Int32(16)) * fx.Int32(4)).ir_value()
        ml = [
            fx.Int32(fx.rocdl.ds_bpermute(T.i32, lc4, mask_a.ir_value())),
            fx.Int32(fx.rocdl.ds_bpermute(T.i32, lc_hi4, mask_a.ir_value())),
            fx.Int32(fx.rocdl.ds_bpermute(T.i32, lc4, mask_b.ir_value())),
            fx.Int32(fx.rocdl.ds_bpermute(T.i32, lc_hi4, mask_b.ir_value())),
        ]
        any_mask = ml[0] | ml[1] | ml[2] | ml[3]
        needs_replay = any_mask != zero
        wave_any_val = _wave_or(any_mask, lane)
        flag_write = scf.IfOp(_raw(lane == zero))
        with ir.InsertionPoint(flag_write.then_block):
            llvm.store(
                wave_any_val.ir_value(),
                (sm.words.ptr + RFLAG_WORD + wave).llvm_ptr,
                alignment=4,
            )
            scf.YieldOp([])
        _barrier()
        wf = [
            fx.Int32(
                llvm.load(
                    T.i32,
                    (sm.words.ptr + RFLAG_WORD + fx.Int32(g)).llvm_ptr,
                    alignment=4,
                )
            )
            for g in range_constexpr(4)
        ]
        wg_any = (wf[0] | wf[1] | wf[2] | wf[3]) != zero
        wg_replay = scf.IfOp(_raw(wg_any))
        with ir.InsertionPoint(wg_replay.then_block):
            mask_write = scf.IfOp(_raw(lane_group == zero))
            with ir.InsertionPoint(mask_write.then_block):
                for g in range_constexpr(4):
                    llvm.store(
                        ml[g].ir_value(),
                        (
                            sm.words.ptr
                            + RMASK_WORD
                            + col_local * fx.Int32(4)
                            + fx.Int32(g)
                        ).llvm_ptr,
                        alignment=4,
                    )
                scf.YieldOp([])
            _barrier()
            comp_if = scf.IfOp(_raw(wave == zero))
            with ir.InsertionPoint(comp_if.then_block):
                ccol = lane
                mb = RMASK_WORD + ccol * fx.Int32(4)
                m0 = fx.Int32(
                    llvm.load(T.i32, (sm.words.ptr + mb).llvm_ptr, alignment=4)
                )
                m1 = fx.Int32(
                    llvm.load(T.i32, (sm.words.ptr + mb + one).llvm_ptr, alignment=4)
                )
                m2 = fx.Int32(
                    llvm.load(
                        T.i32,
                        (sm.words.ptr + mb + fx.Int32(2)).llvm_ptr,
                        alignment=4,
                    )
                )
                m3 = fx.Int32(
                    llvm.load(
                        T.i32,
                        (sm.words.ptr + mb + fx.Int32(3)).llvm_ptr,
                        alignment=4,
                    )
                )
                act = (m0 | m1 | m2 | m3) != zero
                u0 = m0
                u1 = m1
                u2 = m2
                u3 = m3
                for bit_i in (1, 2, 4, 8, 16, 32):
                    xl = _xor(ccol, fx.Int32(bit_i))
                    addr = (xl * fx.Int32(4)).ir_value()
                    u0 = u0 | fx.Int32(fx.rocdl.ds_bpermute(T.i32, addr, u0.ir_value()))
                    u1 = u1 | fx.Int32(fx.rocdl.ds_bpermute(T.i32, addr, u1.ir_value()))
                    u2 = u2 | fx.Int32(fx.rocdl.ds_bpermute(T.i32, addr, u2.ir_value()))
                    u3 = u3 | fx.Int32(fx.rocdl.ds_bpermute(T.i32, addr, u3.ir_value()))
                inc = act.select(one, zero)
                for off in (1, 2, 4, 8, 16, 32):
                    ge = ccol >= fx.Int32(off)
                    src = ge.select(ccol - fx.Int32(off), zero)
                    addr = (src * fx.Int32(4)).ir_value()
                    val = fx.Int32(fx.rocdl.ds_bpermute(T.i32, addr, inc.ir_value()))
                    inc = inc + ge.select(val, zero)
                excl = inc - act.select(one, zero)
                total = fx.Int32(
                    fx.rocdl.ds_bpermute(
                        T.i32,
                        (fx.Int32(63) * fx.Int32(4)).ir_value(),
                        inc.ir_value(),
                    )
                )
                list_if = scf.IfOp(_raw(act))
                with ir.InsertionPoint(list_if.then_block):
                    llvm.store(
                        ccol.ir_value(),
                        (sm.words.ptr + RLIST_TEMP + excl).llvm_ptr,
                        alignment=4,
                    )
                    scf.YieldOp([])
                meta_if = scf.IfOp(_raw(lane == zero))
                with ir.InsertionPoint(meta_if.then_block):
                    for g, ug in enumerate((u0, u1, u2, u3)):
                        llvm.store(
                            ug.ir_value(),
                            (sm.words.ptr + RFLAG_WORD + fx.Int32(g)).llvm_ptr,
                            alignment=4,
                        )
                    llvm.store(
                        total.ir_value(),
                        (sm.words.ptr + RCOUNT_WORD).llvm_ptr,
                        alignment=4,
                    )
                    scf.YieldOp([])
                scf.YieldOp([])
            _barrier()
            pack_if = scf.IfOp(_raw(tid < fx.Int32(16)))
            with ir.InsertionPoint(pack_if.then_block):
                k = fx.Int32(tid)
                base = RLIST_TEMP + k * fx.Int32(4)
                l0 = fx.Int32(
                    llvm.load(T.i32, (sm.words.ptr + base).llvm_ptr, alignment=4)
                )
                l1 = fx.Int32(
                    llvm.load(T.i32, (sm.words.ptr + base + one).llvm_ptr, alignment=4)
                )
                l2 = fx.Int32(
                    llvm.load(
                        T.i32,
                        (sm.words.ptr + base + fx.Int32(2)).llvm_ptr,
                        alignment=4,
                    )
                )
                l3 = fx.Int32(
                    llvm.load(
                        T.i32,
                        (sm.words.ptr + base + fx.Int32(3)).llvm_ptr,
                        alignment=4,
                    )
                )
                packed = (
                    l0
                    | _shl(l1, fx.Int32(8))
                    | _shl(l2, fx.Int32(16))
                    | _shl(l3, fx.Int32(24))
                )
                llvm.store(
                    packed.ir_value(),
                    (sm.words.ptr + RLIST_WORD + k).llvm_ptr,
                    alignment=4,
                )
                scf.YieldOp([])
            _barrier()
            ncols = fx.Int32(
                llvm.load(
                    T.i32,
                    (sm.words.ptr + RCOUNT_WORD).llvm_ptr,
                    alignment=4,
                )
            )
            wm = [
                fx.Int32(
                    llvm.load(
                        T.i32,
                        (sm.words.ptr + RFLAG_WORD + fx.Int32(g)).llvm_ptr,
                        alignment=4,
                    )
                )
                for g in range_constexpr(4)
            ]
            target_wave = (gx + gy) & fx.Int32(3)
            gslot = (wave + fx.Int32(4) - target_wave) & fx.Int32(3)
            init_loop = scf.ForOp(
                gslot.ir_value(),
                ncols.ir_value(),
                fx.Int32(4).ir_value(),
                [],
            )
            with ir.InsertionPoint(init_loop.body):
                rank = fx.Int32(init_loop.induction_variable)
                warg = fx.Int32(
                    llvm.load(
                        T.i32,
                        (sm.words.ptr + RLIST_WORD + _shr(rank, fx.Int32(2))).llvm_ptr,
                        alignment=4,
                    )
                )
                lshift = _shl(rank & fx.Int32(3), fx.Int32(3))
                ilocal = _shr(warg, lshift) & fx.Int32(0xFF)
                llvm.store(
                    zero_f.ir_value(),
                    (sm.words.ptr + ilocal * fx.Int32(64) + lane).llvm_ptr,
                    alignment=4,
                )
                scf.YieldOp([])
            state_types = [T.i32] * 4
            init_state = [m.ir_value() for m in wm]
            wloop = scf.WhileOp(state_types, init_state)
            before = ir.Block.create_at_start(wloop.before, state_types)
            after = ir.Block.create_at_start(wloop.after, state_types)
            with ir.InsertionPoint(before):
                bargs = before.arguments
                bm0 = fx.Int32(bargs[0])
                bm1 = fx.Int32(bargs[1])
                bm2 = fx.Int32(bargs[2])
                bm3 = fx.Int32(bargs[3])
                more = (bm0 | bm1 | bm2 | bm3) != zero
                scf.ConditionOp(_raw(more), list(bargs))
            with ir.InsertionPoint(after):
                aargs = after.arguments
                w0 = fx.Int32(aargs[0])
                w1 = fx.Int32(aargs[1])
                w2 = fx.Int32(aargs[2])
                w3 = fx.Int32(aargs[3])
                nz0 = w0 != zero
                nz2 = w2 != zero
                p0nz = (w0 | w1) != zero
                m01 = nz0.select(w0, w1)
                g01 = nz0.select(zero, one)
                m23 = nz2.select(w2, w3)
                g23 = nz2.select(fx.Int32(2), fx.Int32(3))
                wmask = p0nz.select(m01, m23)
                group = p0nz.select(g01, g23)
                wrem = wmask & (wmask - one)
                nw0 = (group == zero).select(wrem, w0)
                nw1 = (group == one).select(wrem, w1)
                nw2 = (group == fx.Int32(2)).select(wrem, w2)
                nw3 = (group == fx.Int32(3)).select(wrem, w3)
                stage = fx.Int32(llvm.intr_cttz(wmask.ir_value(), False))
                bit = _shl(one, stage)
                block = stage * fx.Int32(4) + group
                compute_if = scf.IfOp(_raw(gslot < ncols))
                with ir.InsertionPoint(compute_if.then_block):
                    src_pack = fx.Int32(
                        llvm.load(
                            T.i32,
                            (sm.words.ptr + MS_WORD + lane).llvm_ptr,
                            alignment=4,
                        )
                    )
                    src_row = _shr(src_pack, fx.Int32(16))
                    xoff = fx.Int64(src_row) * fx.Int64(K) + fx.Int64(
                        block * fx.Int32(32)
                    )
                    xraw = llvm.load(
                        T.vec(16, T.i32),
                        (x + xoff).llvm_ptr,
                        alignment=16,
                    )
                    xvec = fx.Vector(xraw)
                    col_loop = scf.ForOp(
                        gslot.ir_value(),
                        ncols.ir_value(),
                        fx.Int32(4).ir_value(),
                        [],
                    )
                    with ir.InsertionPoint(col_loop.body):
                        rank = fx.Int32(col_loop.induction_variable)
                        warg = fx.Int32(
                            llvm.load(
                                T.i32,
                                (
                                    sm.words.ptr + RLIST_WORD + _shr(rank, fx.Int32(2))
                                ).llvm_ptr,
                                alignment=4,
                            )
                        )
                        lshift = _shl(rank & fx.Int32(3), fx.Int32(3))
                        clocal = _shr(warg, lshift) & fx.Int32(0xFF)
                        cglob = gx * fx.Int32(64) + clocal
                        origin = (
                            (fx.Int64(expert) * fx.Int64(N) + fx.Int64(cglob))
                            * fx.Int64(blocks)
                            + fx.Int64(block)
                        ) * fx.Int64(17)
                        maskw = fx.Int32(
                            llvm.load(
                                T.i32,
                                (
                                    sm.words.ptr
                                    + RMASK_WORD
                                    + clocal * fx.Int32(4)
                                    + group
                                ).llvm_ptr,
                                alignment=4,
                            )
                        )
                        lane_act = (maskw & bit) != zero
                        act_if = scf.IfOp(_raw(lane_act))
                        with ir.InsertionPoint(act_if.then_block):
                            acc_addr = clocal * fx.Int32(64) + lane
                            old = fx.Float32(
                                llvm.load(
                                    T.f32,
                                    (sm.words.ptr + acc_addr).llvm_ptr,
                                    alignment=4,
                                )
                            )
                            codes, scale_d = _load_codes(weight, origin)
                            dot = zero_f
                            for k in range_constexpr(16):
                                pv = _dot2(codes[k], xvec[k], zero_f)
                                dot = fx.Float32(dot + pv)
                            val = fx.Float32(dot * scale_d)
                            llvm.store(
                                fx.Float32(old + val).ir_value(),
                                (sm.words.ptr + acc_addr).llvm_ptr,
                                alignment=4,
                            )
                            scf.YieldOp([])
                        scf.YieldOp([])
                    scf.YieldOp([])
                scf.YieldOp(
                    [
                        nw0.ir_value(),
                        nw1.ir_value(),
                        nw2.ir_value(),
                        nw3.ir_value(),
                    ]
                )
            _barrier()
            scf.YieldOp([])

        slice_live = []
        for s in range_constexpr(4):
            start_raw = fx.Int32(
                llvm.load(
                    T.i32,
                    (sm.words.ptr + MS_WORD + fx.Int32(s * 16)).llvm_ptr,
                    alignment=4,
                )
            )
            start_present = (start_raw & one) != zero
            row_in = bucket + fx.Int32(s * 16) < dispatch_rows
            slice_live.append(row_in & start_present)
        for s in range_constexpr(4):
            for i in range_constexpr(4):
                rel = s * 16 + lane_group * 4 + i
                wrap = fx.Int32(
                    llvm.load(
                        T.i32,
                        (sm.words.ptr + MS_WORD + fx.Int32(rel)).llvm_ptr,
                        alignment=4,
                    )
                )
                row_ok = (wrap & fx.Int32(2)) != zero
                invv = fx.Float32(
                    llvm.load(
                        T.f32,
                        (sm.words.ptr + INV_WORD + fx.Int32(rel)).llvm_ptr,
                        alignment=4,
                    )
                )
                write = slice_live[s] & row_ok & inside_col
                acc = fx.Float32(accs[s][i])
                rep = fx.Float32(
                    llvm.load(
                        T.f32,
                        (
                            sm.words.ptr + col_local * fx.Int32(64) + fx.Int32(rel)
                        ).llvm_ptr,
                        alignment=4,
                    )
                )
                dotv = needs_replay.select(fx.Float32(acc + rep), acc)
                val = fx.Float32(dotv * invv)
                out_row = bucket + fx.Int32(rel)
                st = scf.IfOp(_raw(write))
                with ir.InsertionPoint(st.then_block):
                    ooff = fx.Int64(out_row) * fx.Int64(N) + fx.Int64(col)
                    llvm.store(
                        val.ir_value(),
                        (out + ooff).llvm_ptr,
                        alignment=4,
                    )
                    scf.YieldOp([])
        scf.YieldOp([])


@fx.struct
class _Smem:
    words: fx.Array[fx.Int32, TOTAL_WORDS, 16]


@cache
def _kernel():
    @flyc.kernel(
        name="aiter_mxfp4_experts_gfx908",
        known_block_size=[THREADS, 1, 1],
    )
    def kernel(
        count: fx.Pointer,
        occupied: fx.Pointer,
        tiles: fx.Pointer,
        map_: fx.Pointer,
        x: fx.Pointer,
        factors: fx.Pointer,
        weight: fx.Pointer,
        out: fx.Pointer,
        kind: fx.Int32,
        G: fx.Int32,
        M: fx.Int32,
        K: fx.Int32,
        N: fx.Int32,
        X: fx.Int32,
        Tlen: fx.Int32,
        minimum: fx.Int32,
        clip: fx.Int32,
    ):
        _body(
            count,
            occupied,
            tiles,
            map_,
            x,
            factors,
            weight,
            out,
            kind,
            G,
            M,
            K,
            N,
            X,
            Tlen,
            minimum,
            clip,
        )

    @flyc.jit
    def launch(
        count: fx.Pointer,
        occupied: fx.Pointer,
        tiles: fx.Pointer,
        map_: fx.Pointer,
        x: fx.Pointer,
        factors: fx.Pointer,
        weight: fx.Pointer,
        out: fx.Pointer,
        kind: fx.Int32,
        G: fx.Int32,
        M: fx.Int32,
        K: fx.Int32,
        N: fx.Int32,
        X: fx.Int32,
        Tlen: fx.Int32,
        minimum: fx.Int32,
        clip: fx.Int32,
        columns: fx.Int32,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(
            count,
            occupied,
            tiles,
            map_,
            x,
            factors,
            weight,
            out,
            kind,
            G,
            M,
            K,
            N,
            X,
            Tlen,
            minimum,
            clip,
        ).launch(
            grid=(columns, rows, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch


def launch_grouped_mxfp4(
    count,
    occupied,
    tiles,
    map_,
    x,
    factors,
    weight,
    out,
    *,
    kind,
    G,
    M,
    K,
    N,
    X,
    T,
    minimum,
    clip,
    columns,
    rows,
    stream=None,
):
    """Launch the grouped MXFP4 expert kernel on gfx908."""
    import torch

    if stream is None:
        stream = fx.Stream(torch.cuda.current_stream(x.device))
    ptrs = [
        flyc.from_c_void_p(fx.Int32, count.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Int32, occupied.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Int32, tiles.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Int32, map_.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Float16, x.data_ptr(), assumed_align=16),
        flyc.from_c_void_p(fx.Float32, factors.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Uint8, weight.data_ptr(), assumed_align=1),
        flyc.from_c_void_p(fx.Float32, out.data_ptr(), assumed_align=4),
    ]
    _run_compiled(
        _kernel(),
        *ptrs,
        kind,
        G,
        M,
        K,
        N,
        X,
        T,
        minimum,
        clip,
        columns,
        rows,
        stream,
    )
