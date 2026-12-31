# SPDX-License-Identifier: Apache-2.0
"""QSA indexer scorer for gfx908 (FlyDSL): q . compressed keys -> selection keys.

One block (256 threads, four wavefronts) scores sixteen query rows against
shared compressed-key tiles of sixty-four columns. The sixty-four A rows
(sixteen tokens x four heads) live in MFMA A-operand registers (each
wavefront owns four tokens), every key tile is loaded once into LDS by the
block and consumed by four full 16x16x16 MFMA tiles per k step. The epilogue
applies the per-head relu, sums the four heads in fp32, divides by the score
divisor and packs (score bits << 32) | (0x7FFFFFFF - column), the key format
of the radix selector; columns outside a row's visible range or on an invalid
page are -1. On row blocks where the Triton tiled kernel takes its uniform
path the scores are bit-identical (the same eight chained MFMA steps and the
same sequential head sum per (row, key)). Where Triton takes its one-row
path (a 32-row block spanning requests) the two differ by at most one fp32
ulp on ~5% of keys -- both have the same 1.4e-6 maximum error against an
fp64 reference; Triton's own two paths differ by the same amount. Blocks
whose sixteen rows span several requests (the uniform path shares one page
table row) score one wavefront per token instead, with the key tiles staged
per wavefront. The Triton kernel `_qsa_mqa_paged_tiled_kernel` in
int8-vllm is the reference this port is validated against; serve it with
VLLM_QSA_FLYDSL_SCORE=0 to get that reference. The wrapper narrows int64
metadata tensors (serving builds logical_positions as int64) to int32.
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
ROWS = 16  # query rows per block
KEYS = 64  # keys per tile
DIM = 128
K_STRIDE = 136  # LDS halves per key row (272 B)
K_HALVES = KEYS * K_STRIDE
VALID_OFF = K_HALVES  # 64 per-key validity words (int32, byte offset * 2)
INFO_OFF = VALID_OFF + KEYS  # sixteen requests, then sixteen visible counts
TOTAL = INFO_OFF + 64  # 32 int32 words = 64 halves


@fx.struct
class _Smem:
    # One flat array; the int32 words at the tail are addressed through an
    # int32 view of the same base.
    w: fx.Array[fx.Float16, TOTAL, 16]


def _raw(value):
    return value.ir_value() if hasattr(value, "ir_value") else value


def _minimum(a, b):
    return fx.Int32(arith.select((a < b).ir_value(), _raw(a), _raw(b)))


def _maximum(a, b):
    return fx.Int32(arith.select((a > b).ir_value(), _raw(a), _raw(b)))


def _select(cond, a, b):
    return fx.Int32(arith.select(_raw(cond), _raw(a), _raw(b)))


def _fselect(cond, a, b):
    return fx.Float32(arith.select(_raw(cond), _raw(a), _raw(b)))


def _score(
    q, stride_q_row, stride_q_head, stride_q_dim,
    k_cache, stride_cache_block, stride_cache_token, stride_cache_dim,
    page_table, stride_table_req, stride_table_page,
    token_to_req, positions, seq_lens,
    logits, visible_out, stride_logits_row,
    rows, columns, num_pages, num_requests, table_width, page_size, ratio,
    divisor, tile_groups,
):
    f16x4 = T.vec(4, T.f16)
    f16x8 = T.vec(8, T.f16)
    f32x4 = T.vec(4, T.f32)
    perm = ir.Attribute.parse("#rocdl<mfma_perm_b none>")
    zero = fx.Float32(0.0)
    i32p = fx.PointerType.get(T.i32, 2, 16)

    def load4(pointer, offset):
        return fx.Vector(llvm.load(f16x4, (pointer + offset).llvm_ptr, alignment=8))

    def mfma(a, b, c):
        return fx.Vector(rocdl.mfma_f32_16x16x16f16_(f32x4, a, b, c, 0, 0, perm))

    def wait_lgkm():
        llvm.inline_asm(res=None, operands_=[], asm_string="s_waitcnt lgkmcnt(0)", constraints="~{memory}", has_side_effects=True)

    def barrier():
        """Block barrier as opaque inline asm: inside a loop a gpu.barrier was
        folded into the loop header behind exec-zero branches and deadlocked."""
        llvm.inline_asm(res=None, operands_=[], asm_string="s_waitcnt lgkmcnt(0)\ns_barrier", constraints="~{memory}", has_side_effects=True)

    def pack_store(acc, row, col, ok):
        """Per-head relu, fp32 head sum, divisor, selection key, masked store."""
        # q/k rows beyond the tensor are never read: clamp every row index.
        total = (
            _fselect(acc[0] > zero, acc[0], zero)
            + _fselect(acc[1] > zero, acc[1], zero)
            + _fselect(acc[2] > zero, acc[2], zero)
            + _fselect(acc[3] > zero, acc[3], zero)
        ) / divisor
        bits = fx.Int32(arith.bitcast(T.i32, total.ir_value()))
        key = (bits.to(fx.Int64) * fx.Int64(1 << 32)) | (fx.Int32(0x7FFFFFFF) - col).to(fx.Int64)
        value = fx.Int64(arith.select(_raw(ok), _raw(key), fx.Int32(-1).to(fx.Int64).ir_value()))
        llvm.store(_raw(value), (logits + fx.Int64(row) * stride_logits_row + col).llvm_ptr, alignment=8)

    lds = fx.SharedAllocator().allocate(_Smem).peek()
    base_i32 = fx.ptrtoint(lds.w.ptr)
    words = fx.inttoptr(i32p, base_i32)
    valid_word = fx.inttoptr(i32p, base_i32 + VALID_OFF * 2)
    info = fx.inttoptr(i32p, base_i32 + INFO_OFF * 2)

    tid = fx.Int32(fx.gpu.thread_id("x"))
    lane = tid & 63
    wave = tid >> 6
    l16 = lane & 15
    h16 = lane >> 4
    row0 = fx.Int32(fx.gpu.block_id("x")) * ROWS
    first_tile = fx.Int32(fx.gpu.block_id("y"))
    arow = wave * 16 + l16  # A-operand row: token (arow >> 2), head (arow & 3)
    token = arow >> 2
    head = arow & 3
    row = row0 + token
    row_ok = row < rows
    row_c = _minimum(row, _maximum(rows - 1, fx.Int32(0)))
    request = _select(row_ok, fx.Int32(token_to_req[row_c]), fx.Int32(-1))
    active = (request >= 0) & (request < num_requests)
    safe_request = _minimum(_maximum(request, fx.Int32(0)), _maximum(num_requests - 1, fx.Int32(0)))
    position = _select(row_ok, fx.Int32(positions[row_c]), fx.Int32(0))
    length = _select(active, fx.Int32(seq_lens[safe_request]), fx.Int32(0))
    visible = _minimum(_minimum((position + 1) // ratio, length // ratio), columns)
    visible = _select(active & row_ok, visible, fx.Int32(0))
    # Share the sixteen tokens' request and visible range through LDS.
    info[token] = request
    info[16 + token] = visible
    store_vis = scf.IfOp(((head == 0) & row_ok).ir_value())
    with ir.InsertionPoint(store_vis.then_block):
        visible_out[row] = visible
        scf.YieldOp([])
    fx.gpu.barrier()
    # A-operand layout: lane l holds row (l & 15), dims k * 16 + (l >> 4) * 4 .. +3.
    qbase = q + fx.Int64(row_c) * stride_q_row + fx.Int64(head) * stride_q_head
    qa = [load4(qbase, (k * 16 + h16 * 4) * stride_q_dim) for k in range(DIM // 16)]
    # C layout: the lane's four values are the four heads of token
    # (l >> 4) of this wavefront at key column (l & 15); the epilogue writes
    # and validates that token's row, not the lane's own A-row token.
    crow = row0 + wave * 4 + h16
    crow_ok = crow < rows
    c_request = fx.Int32(info[wave * 4 + h16])
    c_visible = fx.Int32(info[16 + wave * 4 + h16])
    c_active = (c_request >= 0) & (c_request < num_requests)
    # A uniform block shares one page table row; otherwise one wavefront per token.
    reqs = [fx.Int32(info[t]) for t in range(16)]
    vis = [fx.Int32(info[16 + t]) for t in range(16)]
    min_req = reqs[0]
    max_req = reqs[0]
    max_visible = vis[0]
    for t in range(1, 16):
        min_req = _minimum(min_req, reqs[t])
        max_req = _maximum(max_req, reqs[t])
        max_visible = _maximum(max_visible, vis[t])
    uniform = min_req == max_req
    request0 = _minimum(_maximum(min_req, fx.Int32(0)), _maximum(num_requests - 1, fx.Int32(0)))
    end_tile = (_minimum(max_visible, columns) + KEYS - 1) // KEYS

    def page_lookup(col, request):
        logical = col // page_size
        offset = col - logical * page_size
        page_ok = (col < columns) & (logical < table_width)
        phys = _select(page_ok, fx.Int32(page_table[request * stride_table_req + _minimum(logical, _maximum(table_width - 1, fx.Int32(0)))]), fx.Int32(-1))
        return offset, page_ok & (phys >= 0) & (phys < num_pages), _maximum(phys, fx.Int32(0))

    paths = scf.IfOp(uniform.ir_value(), has_else=True)
    with ir.InsertionPoint(paths.then_block):
        # Thread t -> key (t >> 2), dim block (t & 3) * 32: two 16-B loads.
        lkey = tid >> 2
        dblk = (tid & 3) * 32
        loop = scf.ForOp(first_tile.ir_value(), end_tile.ir_value(), tile_groups.ir_value(), [])
        with ir.InsertionPoint(loop.body):
            tile = fx.Int32(loop.induction_variable)
            barrier()
            col = tile * KEYS + lkey
            offset, page_valid, phys = page_lookup(col, request0)
            base = k_cache + fx.Int64(phys) * stride_cache_block + fx.Int64(offset) * stride_cache_token + dblk * stride_cache_dim
            kb = lds.w.ptr + lkey * K_STRIDE + dblk
            for j in range(8):
                # Eight 8-byte f16x4 pieces cover the thread's 32 dims
                # (llvm.load of an 8 x f16 vector is mislowered here).
                v = load4(base, (j * 4) * stride_cache_dim)
                llvm.store(v, (kb + j * 4).llvm_ptr, alignment=8)
            valid_word[lkey] = _select(page_valid, fx.Int32(1), fx.Int32(0))
            barrier()
            acc = [fx.Vector.from_elements([zero] * 4) for _ in range(4)]
            for k in range(DIM // 16):
                for s in range(4):
                    kbf = load4(lds.w.ptr, (s * 16 + l16) * K_STRIDE + k * 16 + h16 * 4)
                    acc[s] = mfma(qa[k], kbf, acc[s])
            for s in range(4):
                col = tile * KEYS + s * 16 + l16
                pack_store(acc[s], crow, col, crow_ok & c_active & (col < c_visible) & (col < columns) & (fx.Int32(valid_word[s * 16 + l16]) != 0))
            scf.YieldOp([])
        scf.YieldOp([])
    with ir.InsertionPoint(paths.else_block):
        # Mixed block: each wavefront scores its four tokens one at a time;
        # lanes (l >> 4) == t hold token t's four heads for key column l & 15.
        wave_keys = lds.w.ptr + wave * 16 * K_STRIDE
        for t in range(4):
            tok_request = fx.Int32(info[wave * 4 + t])
            tok_visible = fx.Int32(info[16 + wave * 4 + t])
            tok_active = (tok_request >= 0) & (tok_request < num_requests)
            req_t = _minimum(_maximum(tok_request, fx.Int32(0)), _maximum(num_requests - 1, fx.Int32(0)))
            tok_row = row0 + wave * 4 + t
            mine = h16 == t
            end_t = (_minimum(tok_visible, columns) + KEYS - 1) // KEYS
            loop = scf.ForOp(first_tile.ir_value(), end_t.ir_value(), tile_groups.ir_value(), [])
            with ir.InsertionPoint(loop.body):
                tile = fx.Int32(loop.induction_variable)
                for s in range(4):
                    col = tile * KEYS + s * 16 + l16
                    offset, page_valid, phys = page_lookup(col, req_t)
                    base = k_cache + fx.Int64(phys) * stride_cache_block + fx.Int64(offset) * stride_cache_token + h16 * 32 * stride_cache_dim
                    kb = wave_keys + l16 * K_STRIDE + h16 * 32
                    for j in range(8):
                        v = load4(base, (j * 4) * stride_cache_dim)
                        llvm.store(v, (kb + j * 4).llvm_ptr, alignment=8)
                    wait_lgkm()
                    acc = fx.Vector.from_elements([zero] * 4)
                    for k in range(DIM // 16):
                        kbf = load4(wave_keys, l16 * K_STRIDE + k * 16 + h16 * 4)
                        acc = mfma(qa[k], kbf, acc)
                    # Every lane holds a key fragment for this column, but
                    # only the lane group whose C rows are token t's heads
                    # may store; the others would overwrite it with -1.
                    st = scf.IfOp(mine.ir_value())
                    with ir.InsertionPoint(st.then_block):
                        pack_store(acc, tok_row, col, tok_active & (tok_row < rows) & (col < tok_visible) & (col < columns) & page_valid)
                        scf.YieldOp([])
                scf.YieldOp([])
        scf.YieldOp([])


@cache
def _kernel():
    @flyc.kernel(
        name="aiter_qsa_indexer_score_gfx908",
        known_block_size=[THREADS, 1, 1],
    )
    def score(
        q: fx.Pointer,
        k_cache: fx.Pointer,
        page_table: fx.Pointer,
        token_to_req: fx.Pointer,
        positions: fx.Pointer,
        seq_lens: fx.Pointer,
        logits: fx.Pointer,
        visible_out: fx.Pointer,
        stride_q_row: fx.Int64,
        stride_q_head: fx.Int64,
        stride_q_dim: fx.Int64,
        stride_cache_block: fx.Int64,
        stride_cache_token: fx.Int64,
        stride_cache_dim: fx.Int64,
        stride_table_req: fx.Int64,
        stride_table_page: fx.Int64,
        stride_logits_row: fx.Int64,
        rows: fx.Int32,
        columns: fx.Int32,
        num_pages: fx.Int32,
        num_requests: fx.Int32,
        table_width: fx.Int32,
        page_size: fx.Int32,
        ratio: fx.Int32,
        divisor: fx.Float32,
        tile_groups: fx.Int32,
    ):
        _score(
            q, stride_q_row, stride_q_head, stride_q_dim,
            k_cache, stride_cache_block, stride_cache_token, stride_cache_dim,
            page_table, stride_table_req, stride_table_page,
            token_to_req, positions, seq_lens,
            logits, visible_out, stride_logits_row,
            rows, columns, num_pages, num_requests, table_width, page_size, ratio,
            divisor, tile_groups,
        )

    @flyc.jit
    def launch(
        q: fx.Pointer,
        k_cache: fx.Pointer,
        page_table: fx.Pointer,
        token_to_req: fx.Pointer,
        positions: fx.Pointer,
        seq_lens: fx.Pointer,
        logits: fx.Pointer,
        visible_out: fx.Pointer,
        stride_q_row: fx.Int64,
        stride_q_head: fx.Int64,
        stride_q_dim: fx.Int64,
        stride_cache_block: fx.Int64,
        stride_cache_token: fx.Int64,
        stride_cache_dim: fx.Int64,
        stride_table_req: fx.Int64,
        stride_table_page: fx.Int64,
        stride_logits_row: fx.Int64,
        rows: fx.Int32,
        columns: fx.Int32,
        num_pages: fx.Int32,
        num_requests: fx.Int32,
        table_width: fx.Int32,
        page_size: fx.Int32,
        ratio: fx.Int32,
        divisor: fx.Float32,
        tile_groups: fx.Int32,
        stream: fx.Stream,
    ):
        score(
            q, k_cache, page_table, token_to_req, positions, seq_lens, logits, visible_out,
            stride_q_row, stride_q_head, stride_q_dim, stride_cache_block, stride_cache_token,
            stride_cache_dim, stride_table_req, stride_table_page, stride_logits_row,
            rows, columns, num_pages, num_requests, table_width, page_size, ratio, divisor, tile_groups,
        ).launch(grid=((rows + ROWS - 1) // ROWS, tile_groups, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


def qsa_indexer_score(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    token_to_req: torch.Tensor,
    positions: torch.Tensor,
    seq_lens: torch.Tensor,
    logits: torch.Tensor,
    visible_out: torch.Tensor,
    ratio: int,
    divisor: float,
    tile_groups: int | None = None,
) -> None:
    """Fill ``logits`` (int64 selection keys) and ``visible_out`` like the Triton scorer.

    ``tile_groups`` is the number of blocks each row block's column loop is
    split over. Few row blocks (decode: sixteen rows, every block spanning
    requests) leave the card mostly idle at the default; the default rule
    keeps about 2048 blocks in flight, capped at 256 (measured: 0.12 ms vs
    Triton's 0.15 at sixteen rows, 4.1 ms vs 12.2 at 8192).
    """
    rows, heads, dim = q.shape
    if tile_groups is None:
        tile_groups = min(256, max(16, 2048 // ((rows + 15) // 16)))
    if heads != 4 or dim != DIM:
        raise ValueError("the gfx908 scorer is specialized for four heads of 128 dims")
    if q.dtype != torch.float16 or k_cache.dtype != torch.float16 or logits.dtype != torch.int64:
        raise ValueError("expected fp16 q/k_cache and int64 logits")
    if q.stride(2) != 1 or k_cache.stride(3) != 1 or page_table.stride(1) != 1:
        raise ValueError("q, k_cache and page_table must be unit-stride along their last dim")
    # The kernel reads the metadata as int32. Serving builds logical_positions
    # as int64 (Triton inferred the dtype from the tensor); narrow any int64
    # input, whose values are all below 2**31, instead of reading half words.
    meta = []
    for t in (page_table, token_to_req, positions, seq_lens):
        if t.dtype == torch.int64:
            t = t.to(torch.int32)
        if t.dtype != torch.int32:
            raise ValueError("page_table, token_to_req, positions and seq_lens must be int32 or int64")
        meta.append(t)
    page_table, token_to_req, positions, seq_lens = meta
    ptrs = [
        flyc.from_c_void_p(fx.Float16, t.data_ptr(), assumed_align=16)
        for t in (q, k_cache)
    ] + [
        flyc.from_c_void_p(fx.Int32, t.data_ptr(), assumed_align=4)
        for t in meta
    ] + [
        flyc.from_c_void_p(fx.Int64, logits.data_ptr(), assumed_align=8),
        flyc.from_c_void_p(fx.Int32, visible_out.data_ptr(), assumed_align=4),
    ]
    _run_compiled(
        _kernel(),
        *ptrs,
        q.stride(0), q.stride(1), q.stride(2),
        k_cache.stride(0), k_cache.stride(1), k_cache.stride(3),
        page_table.stride(0), page_table.stride(1),
        logits.stride(0),
        rows, logits.shape[1], k_cache.shape[0], page_table.shape[0], page_table.shape[1],
        k_cache.shape[1], ratio, divisor, tile_groups,
        fx.Stream(torch.cuda.current_stream(q.device)),
    )
