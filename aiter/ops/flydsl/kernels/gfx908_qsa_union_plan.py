# SPDX-License-Identifier: Apache-2.0
"""QSA union planner for gfx908 (FlyDSL).

Per group of sixteen consecutive query rows, the union of their selected
four-token blocks with a bit per (query, token-in-block), built in a
4096-slot shared-memory hash table (compare-store / OR atomics) and
compacted to dense per-group lists. Each block is resolved to its cache
slot (physical page * page_tokens + the block's first token) so the
attention kernel's fetch is a single dependent load. The HIP C++ version
in int8-vllm (benchmarks/kernels/gfx908/qsa_union_plan.cu) is the reference
this port is validated against bit for bit.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, scf
from flydsl.expr.typing import T

from .tensor_shim import _run_compiled

Q_GROUP = 16
THREADS = 256
CAP = 4096
PROBE_ROUNDS = 64
# The three table words per slot plus the per-thread counts fit in 50 KiB.
ROUNDS = -(-CAP // THREADS)  # per-array passes over the 256 threads (16)


# One flat array: raw LDS addresses for the inline-asm atomics are computed
# from its base, and the DSL's per-field pointer arithmetic is not relied on.
TOTAL = 3 * CAP + THREADS + 1
OFF_LO = CAP
OFF_HI = 2 * CAP
OFF_CHUNK = 3 * CAP
OFF_OVERFLOW = TOTAL - 1


@fx.struct
class _Hash:
    w: fx.Array[fx.Int32, TOTAL]


def _raw(value):
    return value.ir_value() if hasattr(value, "ir_value") else value


def _cas_i32(address, expected, value):
    """ds_cmpst_rtn_b32: store value if the LDS word equals expected.

    gfx908 takes the expected value before the data; the old word is returned
    but the caller decides on a plain read-back instead.
    """
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [_raw(address), _raw(expected), _raw(value)],
            "ds_cmpst_rtn_b32 $0, $1, $2, $3",
            "=&v,v,v,v",
            has_side_effects=True,
        )
    )


def _or_i32(address, value):
    """ds_or_rtn_b32: OR value into the LDS word at address."""
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [_raw(address), _raw(value)],
            "ds_or_rtn_b32 $0, $1, $2",
            "=&v,v,v",
            has_side_effects=True,
        )
    )


def _select(cond, a, b):
    """a if cond else b (both int32)."""
    return fx.Int32(arith.select(_raw(cond), _raw(a), _raw(b)))


@cache
def _kernel(width: int):
    entries = Q_GROUP * width
    insert_rounds = -(-entries // THREADS)  # ceil

    @flyc.kernel(
        name="aiter_qsa_union_plan_gfx908",
        known_block_size=[THREADS, 1, 1],
    )
    def plan(
        indices: fx.Pointer,
        pages: fx.Pointer,
        masks: fx.Pointer,
        counts: fx.Pointer,
        token_to_req: fx.Pointer,
        block_table: fx.Pointer,
        table_width: fx.Int32,
        page_tokens: fx.Int32,
        num_pages: fx.Int32,
        rows: fx.Int32,
    ):
        lds = fx.SharedAllocator().allocate(_Hash).peek()
        tid = fx.Int32(fx.gpu.thread_id("x"))
        group = fx.Int32(fx.gpu.block_id("x"))
        row_base = group * Q_GROUP
        keys_base = fx.Int32(fx.ptrtoint(lds.w.ptr))
        lo_base = keys_base + OFF_LO * 4
        hi_base = keys_base + OFF_HI * 4

        init = scf.ForOp(
            fx.Int32(0).ir_value(), fx.Int32(ROUNDS).ir_value(),
            fx.Int32(1).ir_value(), [],
        )
        with ir.InsertionPoint(init.body):
            i = fx.Int32(init.induction_variable) * THREADS + tid
            lds.w[i] = fx.Int32(-1)
            lds.w[OFF_LO + i] = fx.Int32(0)
            lds.w[OFF_HI + i] = fx.Int32(0)
            scf.YieldOp([])
        lds.w[OFF_CHUNK + tid] = fx.Int32(0)
        lds.w[OFF_OVERFLOW] = fx.Int32(0)
        fx.gpu.barrier()

        insert = scf.ForOp(
            fx.Int32(0).ir_value(), fx.Int32(insert_rounds).ir_value(),
            fx.Int32(1).ir_value(), [],
        )
        with ir.InsertionPoint(insert.body):
            e = fx.Int32(insert.induction_variable) * THREADS + tid
            query = e // width
            sel = e % width
            row = row_base + query
            inrange = e < entries
            # Out-of-range rows read a padded (-1) selection and a padded
            # request (-1), both of which skip the insert.
            tok = scf.IfOp(inrange.ir_value(), results_=[T.i32], has_else=True)
            with ir.InsertionPoint(tok.then_block):
                scf.YieldOp([fx.Int32(indices[row * width + sel]).ir_value()])
            with ir.InsertionPoint(tok.else_block):
                scf.YieldOp([fx.Int32(-1).ir_value()])
            token = fx.Int32(tok.results[0])
            req = scf.IfOp(inrange.ir_value(), results_=[T.i32], has_else=True)
            with ir.InsertionPoint(req.then_block):
                scf.YieldOp([fx.Int32(token_to_req[row]).ir_value()])
            with ir.InsertionPoint(req.else_block):
                scf.YieldOp([fx.Int32(-1).ir_value()])
            request = fx.Int32(req.results[0])
            live = (token >= 0) & (request >= 0)
            tok_base = (token >> 2) << 2
            page_idx = tok_base // page_tokens
            phys_ok = scf.IfOp(
                ((live) & (page_idx < table_width)).ir_value(),
                results_=[T.i32], has_else=True,
            )
            with ir.InsertionPoint(phys_ok.then_block):
                scf.YieldOp(
                    [fx.Int32(block_table[request * table_width + page_idx]).ir_value()]
                )
            with ir.InsertionPoint(phys_ok.else_block):
                scf.YieldOp([fx.Int32(-1).ir_value()])
            phys = fx.Int32(phys_ok.results[0])
            live = live & (phys >= 0) & (phys < num_pages)
            # The cache slot is unique per (request, block), so groups that
            # straddle requests keep their blocks apart.
            slot_key = phys * page_tokens + (tok_base - page_idx * page_tokens)
            bit = query * 4 + (token & 3)
            hi_sel = (query >= 8).ir_value()
            word_base = _select(hi_sel, hi_base, lo_base)
            shift = _select(hi_sel, bit - 32, bit)
            hashv = (slot_key * fx.Int32(-1640531535)) & fx.Int32(CAP - 1)

            take = scf.IfOp(live.ir_value())
            with ir.InsertionPoint(take.then_block):
                # Linear probing by round index (no LDS address is carried
                # through the loop). Once the slot holds this page the
                # compare-store is skipped; a page that finds no slot in
                # PROBE_ROUNDS rounds flags an overflow for the caller.
                probe = scf.ForOp(
                    fx.Int32(0).ir_value(), fx.Int32(PROBE_ROUNDS).ir_value(),
                    fx.Int32(1).ir_value(), [fx.Int32(0).ir_value()],
                )
                with ir.InsertionPoint(probe.body):
                    rnd = fx.Int32(probe.induction_variable)
                    done = fx.Int32(probe.inner_iter_args[0])
                    wslot = (hashv + rnd) & fx.Int32(CAP - 1)
                    step = scf.IfOp(
                        (done == 0).ir_value(), results_=[T.i32, T.i32], has_else=True
                    )
                    with ir.InsertionPoint(step.then_block):
                        _cas_i32(keys_base + wslot * 4, fx.Int32(-1), slot_key)
                        cur = fx.Int32(lds.w[wslot])
                        hit = (cur == slot_key).ir_value()
                        orit = scf.IfOp(hit)
                        with ir.InsertionPoint(orit.then_block):
                            _or_i32(
                                word_base + wslot * 4,
                                fx.Int32(arith.shli(fx.Int32(1).ir_value(), shift.ir_value())),
                            )
                            scf.YieldOp([])
                        # No slot took the page in the last round: overflow.
                        over = (cur != slot_key) & (rnd == PROBE_ROUNDS - 1)
                        ov = scf.IfOp(over.ir_value())
                        with ir.InsertionPoint(ov.then_block):
                            lds.w[OFF_OVERFLOW] = fx.Int32(1)
                            scf.YieldOp([])
                        scf.YieldOp(
                            [
                                arith.extui(T.i32, hit),
                                arith.extui(T.i32, over.ir_value()),
                            ]
                        )
                    with ir.InsertionPoint(step.else_block):
                        scf.YieldOp([fx.Int32(0).ir_value(), fx.Int32(0).ir_value()])
                    scf.YieldOp(
                        [fx.Int32(arith.ori(_raw(done), step.results[0])).ir_value()]
                    )
                scf.YieldOp([])  # take
            scf.YieldOp([])  # insert
        fx.gpu.barrier()

        # Atomics-free compaction: per-thread count, prefix (thread 0), scatter.
        mine = scf.ForOp(
            fx.Int32(0).ir_value(), fx.Int32(ROUNDS).ir_value(),
            fx.Int32(1).ir_value(), [fx.Int32(0).ir_value()],
        )
        with ir.InsertionPoint(mine.body):
            i = fx.Int32(mine.induction_variable) * THREADS + tid
            run = fx.Int32(mine.inner_iter_args[0])
            k = fx.Int32(lds.w[i])
            w = fx.Int32(lds.w[OFF_LO + i]) | fx.Int32(lds.w[OFF_HI + i])
            live = (k != -1) & (w != 0)
            run2 = run + fx.Int32(arith.extui(T.i32, live.ir_value()))
            scf.YieldOp([run2.ir_value()])
        lds.w[OFF_CHUNK + tid] = fx.Int32(mine.results[0])
        fx.gpu.barrier()
        # Thread 0 turns the counts into exclusive prefixes.
        total = scf.ForOp(
            fx.Int32(0).ir_value(), fx.Int32(THREADS).ir_value(),
            fx.Int32(1).ir_value(), [fx.Int32(0).ir_value()],
        )
        with ir.InsertionPoint(total.body):
            t = fx.Int32(total.induction_variable)
            running = fx.Int32(total.inner_iter_args[0])
            pre = scf.IfOp((tid == 0).ir_value(), results_=[T.i32], has_else=True)
            with ir.InsertionPoint(pre.then_block):
                cnt = fx.Int32(lds.w[OFF_CHUNK + t])
                lds.w[OFF_CHUNK + t] = running
                scf.YieldOp([cnt.ir_value()])
            with ir.InsertionPoint(pre.else_block):
                scf.YieldOp([fx.Int32(0).ir_value()])
            scf.YieldOp([(running + fx.Int32(pre.results[0])).ir_value()])
        fx.gpu.barrier()
        out_p = pages + group * CAP
        out_m = masks + group * 2 * CAP
        scatter = scf.ForOp(
            fx.Int32(0).ir_value(), fx.Int32(ROUNDS).ir_value(),
            fx.Int32(1).ir_value(), [fx.Int32(lds.w[OFF_CHUNK + tid]).ir_value()],
        )
        with ir.InsertionPoint(scatter.body):
            i = fx.Int32(scatter.induction_variable) * THREADS + tid
            pos = fx.Int32(scatter.inner_iter_args[0])
            k = fx.Int32(lds.w[i])
            wlo = fx.Int32(lds.w[OFF_LO + i])
            whi = fx.Int32(lds.w[OFF_HI + i])
            live = (k != -1) & ((wlo | whi) != 0)
            put = scf.IfOp(live.ir_value())
            with ir.InsertionPoint(put.then_block):
                fx.ptr_store(k, out_p + pos)
                fx.ptr_store(wlo, out_m + pos)
                fx.ptr_store(whi, out_m + CAP + pos)
                scf.YieldOp([])
            scf.YieldOp(
                [fx.Int32(arith.addi(_raw(pos), arith.extui(T.i32, live.ir_value()))).ir_value()]
            )
        done = scf.IfOp((tid == 0).ir_value())
        with ir.InsertionPoint(done.then_block):
            n = fx.Int32(total.results[0])
            flag = fx.Int32(lds.w[OFF_OVERFLOW]) * fx.Int32(-2147483648)
            fx.ptr_store(n | flag, counts + group)
            scf.YieldOp([])

    @flyc.jit
    def launch(
        indices: fx.Pointer,
        pages: fx.Pointer,
        masks: fx.Pointer,
        counts: fx.Pointer,
        token_to_req: fx.Pointer,
        block_table: fx.Pointer,
        table_width: fx.Int32,
        page_tokens: fx.Int32,
        num_pages: fx.Int32,
        rows: fx.Int32,
        stream: fx.Stream,
    ):
        plan(
            indices, pages, masks, counts, token_to_req, block_table,
            table_width, page_tokens, num_pages, rows,
        ).launch(
            grid=((rows + Q_GROUP - 1) // Q_GROUP, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch


def qsa_union_plan(
    indices: torch.Tensor,
    token_to_req: torch.Tensor,
    block_table: torch.Tensor,
    page_tokens: int,
    num_pages: int,
    pages: torch.Tensor | None = None,
    masks: torch.Tensor | None = None,
    counts: torch.Tensor | None = None,
):
    """Plan the union of sixteen-row groups of a [rows, width] int32 selection.

    Returns ``(pages, masks, counts)``: pages [groups, 4096] int32 (resolved
    cache slots), masks [groups, 2, 4096] int32 (bit ``query * 4 +
    token_in_block``; word 0 = queries 0-7), counts [groups] int32 (bit 31
    set = the group's union overflowed the table). Caller-provided buffers
    with at least ``groups`` rows are written in place.
    """
    if indices.dtype != torch.int32 or indices.ndim != 2 or not indices.is_cuda:
        raise ValueError("expected a CUDA int32 [rows, width] selection")
    if indices.stride(1) != 1:
        indices = indices.contiguous()
    rows, width = indices.shape
    groups = (rows + Q_GROUP - 1) // Q_GROUP
    device = indices.device
    pages = pages if pages is not None else torch.empty((groups, CAP), dtype=torch.int32, device=device)
    masks = masks if masks is not None else torch.empty((groups, 2, CAP), dtype=torch.int32, device=device)
    counts = counts if counts is not None else torch.empty((groups,), dtype=torch.int32, device=device)
    if (
        pages.shape[1] != CAP
        or masks.shape[1:] != (2, CAP)
        or min(pages.shape[0], masks.shape[0], counts.shape[0]) < groups
    ):
        raise ValueError("planner output buffers must hold [groups, 4096], [groups, 2, 4096] and [groups]")
    if rows:
        pointers = [
            flyc.from_c_void_p(fx.Int32, t.data_ptr(), assumed_align=4)
            for t in (indices, pages, masks, counts, token_to_req, block_table)
        ]
        _run_compiled(
            _kernel(width),
            *pointers,
            block_table.shape[1],
            page_tokens,
            num_pages,
            rows,
            fx.Stream(torch.cuda.current_stream(device)),
        )
    return pages, masks, counts
