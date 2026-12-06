# SPDX-License-Identifier: Apache-2.0
"""QSA union planner for gfx908: shared pages of sixteen neighbouring queries.

The sparse-attention selection of neighbouring queries overlaps heavily (a
group of sixteen 40k-context queries selects about 950 distinct four-token
pages where each query alone selects 445). This kernel makes that reuse
explicit: per group of sixteen query rows it builds, in shared memory, the
union of the selected pages with a bit per (query, token-in-page), then
compacts it to dense per-group lists:

* ``pages``  [groups, cap] int32: page ids (``token >> 2``), ``-1`` padding;
* ``masks``  [groups, cap] int32: bit ``query * 4 + (token & 3)`` set when
  that query selected that token (bit 31 of the word is unused);
* ``counts`` [groups] int32: entries used.

A page is inserted with a compare-store in a linear-probed hash table and
its mask is OR-ed in; both are LDS atomics emitted as inline assembly
(the DSL build exposes no ROCDL ops for them). Compaction is atomics-free:
each thread counts the live keys in its chunk, thread 0 prefix-sums the 256
counts, then every thread scatters its keys. Not sorted: entry order is the
hash-table order.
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
PROBE_ROUNDS = 64


@fx.struct
class _Hash:
    keys: fx.Array[fx.Int32, 2048]
    lo: fx.Array[fx.Int32, 2048]
    hi: fx.Array[fx.Int32, 2048]
    chunk: fx.Array[fx.Int32, THREADS]


def _raw(value):
    return value.ir_value() if hasattr(value, "ir_value") else value


def _cas_i32(address, value, expected):
    """ds_cmpst_rtn_b32: store ``value`` if the LDS word at ``address`` equals ``expected``; return the old word (gfx908 takes the expected value before the data)."""
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [_raw(address), _raw(value), _raw(expected)],
            "ds_cmpst_rtn_b32 $0, $1, $3, $2",
            "=&v,v,v,v",
            has_side_effects=True,
        )
    )


def _or_i32(address, value):
    """ds_or_rtn_b32: OR ``value`` into the LDS word at ``address``; return the old word."""
    return fx.Int32(
        llvm.inline_asm(
            T.i32,
            [_raw(address), _raw(value)],
            "ds_or_rtn_b32 $0, $1, $2",
            "=&v,v,v",
            has_side_effects=True,
        )
    )


@cache
def _kernel(width: int):
    entries = Q_GROUP * width

    @flyc.kernel(known_block_size=[THREADS, 1, 1])
    def plan(
        indices: fx.Pointer,
        pages: fx.Pointer,
        masks: fx.Pointer,
        counts: fx.Pointer,
        rows: fx.Int32,
        stage: fx.Int32,
    ):
        lds = fx.SharedAllocator().allocate(_Hash).peek()
        tid = fx.Int32(fx.gpu.thread_id("x"))
        group = fx.Int32(fx.gpu.block_id("x"))
        row_base = group * Q_GROUP
        keys_base = fx.Int32(fx.ptrtoint(lds.keys.ptr))
        lo_base = fx.Int32(fx.ptrtoint(lds.lo.ptr))
        hi_base = fx.Int32(fx.ptrtoint(lds.hi.ptr))
        for i in range(8):
            slot = i * THREADS + tid
            lds.keys[slot] = fx.Int32(-1)
            lds.lo[slot] = fx.Int32(0)
            lds.hi[slot] = fx.Int32(0)
            if i == 0:
                lds.chunk[tid] = fx.Int32(0)
        fx.gpu.barrier()

        # Debug: group 0 writes its LDS base offsets into pages[0, 0..2].
        for k, b in enumerate((keys_base, lo_base, hi_base)):
            dbg = scf.IfOp(((tid == k) & (group == 0)).ir_value())
            with ir.InsertionPoint(dbg.then_block):
                fx.ptr_store(b, pages + k)
                scf.YieldOp([])
        fx.gpu.barrier()
        # Insert every (query, selected token) of the group.
        limit = fx.min(stage, fx.Int32(1)) * entries  # stage>=1 inserts
        insert = scf.ForOp(
            fx.Int32(0).ir_value(),
            limit.ir_value(),
            fx.Int32(THREADS).ir_value(),
            [],
        )
        with ir.InsertionPoint(insert.body):
            e = fx.Int32(insert.induction_variable) + tid
            query = e // width
            sel = e % width
            row = row_base + query
            # The loop rounds the entry count up to a multiple of the thread
            # count, so the tail may point past the last row or column: the
            # load is issued only for in-range entries.
            inrange = (e < entries) & (row < rows)
            ld = scf.IfOp(inrange.ir_value(), results_=[T.i32], has_else=True)
            with ir.InsertionPoint(ld.then_block):
                scf.YieldOp([fx.Int32(indices[row * width + sel]).ir_value()])
            with ir.InsertionPoint(ld.else_block):
                scf.YieldOp([fx.Int32(-1).ir_value()])
            token = fx.Int32(ld.results[0])
            ilive = token >= 0
            take = scf.IfOp(ilive.ir_value())
            with ir.InsertionPoint(take.then_block):
                page = token >> 2
                bit = query * 4 + (token & 3)
                # Bounded linear probing: at most PROBE_ROUNDS slots, each
                # round a no-op once a slot has taken the page.
                # Linear probing by round index: slot r is (hash + r) mod
                # cap, so no address is carried through the loop. Once a
                # slot has taken the page the compare-store stores -1 over
                # -1 (a no-op) and the OR is skipped.
                probe = scf.ForOp(
                    fx.Int32(0).ir_value(),
                    fx.Int32(PROBE_ROUNDS).ir_value(),
                    fx.Int32(1).ir_value(),
                    [fx.Int32(0).ir_value()],
                )
                with ir.InsertionPoint(probe.body):
                    rnd = fx.Int32(probe.induction_variable)
                    wdone = fx.Int32(probe.inner_iter_args[0])
                    wslot = ((page * fx.Int32(-1640531535)) + rnd) & 2047
                    value = page + wdone * (fx.Int32(-1) - page)
                    _cas_i32(keys_base + wslot * 4, value, fx.Int32(-1))
                    # Decide on the slot's content, not the compare-store's
                    # return: a stored or already-present page reads back.
                    cur = fx.Int32(lds.keys[wslot])
                    hit = (cur == page) & (wdone == 0)
                    mark = scf.IfOp(hit.ir_value())
                    with ir.InsertionPoint(mark.then_block):
                        low = scf.IfOp((query < 8).ir_value(), has_else=True)
                        with ir.InsertionPoint(low.then_block):
                            _or_i32(lo_base + wslot * 4, fx.Int32(1) << bit)
                            scf.YieldOp([])
                        with ir.InsertionPoint(low.else_block):
                            _or_i32(hi_base + wslot * 4, fx.Int32(1) << (bit - 32))
                            scf.YieldOp([])
                        scf.YieldOp([])
                    scf.YieldOp(
                        [
                            (
                                wdone | fx.Int32(arith.extui(T.i32, hit.ir_value()))
                            ).ir_value()
                        ]
                    )
                scf.YieldOp([])  # take.then_block
            scf.YieldOp([])  # insert body
        fx.gpu.barrier()

        # Debug (stage 3): raw table dump for group 0.
        for k in range(8):
            dslot = k * THREADS + tid
            dump = scf.IfOp(((stage == 3) & (group == 0)).ir_value())
            with ir.InsertionPoint(dump.then_block):
                fx.ptr_store(fx.Int32(lds.keys[dslot]), pages + dslot)
                fx.ptr_store(fx.Int32(lds.lo[dslot]), masks + dslot)
                fx.ptr_store(fx.Int32(lds.hi[dslot]), masks + 2048 + dslot)
                scf.YieldOp([])
        # Atomics-free compaction: count per thread chunk, prefix, scatter.
        for k in range(8):
            cslot = k * THREADS + tid
            ckey = fx.Int32(lds.keys[cslot])
            clo = fx.Int32(lds.lo[cslot])
            chi = fx.Int32(lds.hi[cslot])
            clive = (ckey != -1) & ((clo | chi) != 0)
            bump = scf.IfOp(clive.ir_value(), results_=[T.i32], has_else=True)
            with ir.InsertionPoint(bump.then_block):
                scf.YieldOp([fx.Int32(1).ir_value()])
            with ir.InsertionPoint(bump.else_block):
                scf.YieldOp([fx.Int32(0).ir_value()])
            lds.chunk[tid] = fx.Int32(lds.chunk[tid]) + fx.Int32(bump.results[0])
        dbg2 = scf.IfOp(((stage == 3) & (group == 0)).ir_value())
        with ir.InsertionPoint(dbg2.then_block):
            fx.ptr_store(fx.Int32(lds.chunk[tid]), counts + 4 + tid)
            scf.YieldOp([])
        fx.gpu.barrier()
        # Thread 0 replaces each count with its exclusive prefix (read first).
        total = scf.ForOp(
            fx.Int32(0).ir_value(),
            fx.Int32(THREADS).ir_value(),
            fx.Int32(1).ir_value(),
            [fx.Int32(0).ir_value()],
        )
        with ir.InsertionPoint(total.body):
            t = fx.Int32(total.induction_variable)
            trunning = fx.Int32(total.inner_iter_args[0])
            pre = scf.IfOp((tid == 0).ir_value(), results_=[T.i32], has_else=True)
            with ir.InsertionPoint(pre.then_block):
                cnt = fx.Int32(lds.chunk[t])
                lds.chunk[t] = trunning
                scf.YieldOp([cnt.ir_value()])
            with ir.InsertionPoint(pre.else_block):
                scf.YieldOp([fx.Int32(0).ir_value()])
            scf.YieldOp([(trunning + fx.Int32(pre.results[0])).ir_value()])
        fx.gpu.barrier()
        out_p = pages + group * 2048
        out_m = masks + group * 4096
        scatter = scf.ForOp(
            fx.Int32(0).ir_value(),
            fx.Int32(8).ir_value(),
            fx.Int32(1).ir_value(),
            [fx.Int32(lds.chunk[tid]).ir_value()],
        )
        with ir.InsertionPoint(scatter.body):
            si = fx.Int32(scatter.induction_variable)
            pos = fx.Int32(scatter.inner_iter_args[0])
            sslot = si * THREADS + tid
            skey = fx.Int32(lds.keys[sslot])
            slo = fx.Int32(lds.lo[sslot])
            shi = fx.Int32(lds.hi[sslot])
            slive = (skey != -1) & ((slo | shi) != 0)
            put = scf.IfOp((slive & (stage >= 2)).ir_value())
            with ir.InsertionPoint(put.then_block):
                fx.ptr_store(skey, out_p + pos)
                fx.ptr_store(slo, out_m + pos)
                fx.ptr_store(shi, out_m + 2048 + pos)
                scf.YieldOp([])
            step = scf.IfOp(
                (slive & (stage >= 2)).ir_value(), results_=[T.i32], has_else=True
            )
            with ir.InsertionPoint(step.then_block):
                scf.YieldOp([(pos + 1).ir_value()])
            with ir.InsertionPoint(step.else_block):
                scf.YieldOp([pos.ir_value()])
            scf.YieldOp([step.results[0]])
        done = scf.IfOp((tid == 0).ir_value())
        with ir.InsertionPoint(done.then_block):
            fx.ptr_store(fx.Int32(total.results[0]), counts + group)
            scf.YieldOp([])

    @flyc.jit
    def launch(
        indices: fx.Pointer,
        pages: fx.Pointer,
        masks: fx.Pointer,
        counts: fx.Pointer,
        rows: fx.Int32,
        stage: fx.Int32,
        stream: fx.Stream,
    ):
        plan(indices, pages, masks, counts, rows, stage).launch(
            grid=((rows + Q_GROUP - 1) // Q_GROUP, 1, 1),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch


def qsa_union_plan(indices: torch.Tensor, stage: int = 2):
    """Plan the union of sixteen-row groups of a [rows, width] int32 selection.

    Returns ``(pages, masks, counts)``: pages [groups, 2048] int32 (-1 padded),
    masks [groups, 2, 2048] int32 (bit ``query * 4 + token_in_page``, word 0 =
    queries 0-7, word 1 = queries 8-15), counts [groups] int32.
    """
    if indices.dtype != torch.int32 or indices.ndim != 2 or not indices.is_cuda:
        raise ValueError("expected a CUDA int32 [rows, width] selection")
    if indices.stride(1) != 1:
        indices = indices.contiguous()
    rows, width = indices.shape
    groups = (rows + Q_GROUP - 1) // Q_GROUP
    pages = torch.full((groups, 2048), -1, dtype=torch.int32, device=indices.device)
    masks = torch.zeros((groups, 2, 2048), dtype=torch.int32, device=indices.device)
    counts = torch.zeros((groups + 260,), dtype=torch.int32, device=indices.device)
    if rows:
        pointers = [
            flyc.from_c_void_p(fx.Int32, t.data_ptr(), assumed_align=4)
            for t in (indices, pages, masks, counts)
        ]
        _run_compiled(
            _kernel(width),
            *pointers,
            rows,
            stage,
            fx.Stream(torch.cuda.current_stream(indices.device)),
        )
    qsa_union_plan.last_counts = counts
    return pages, masks, counts[:groups]
