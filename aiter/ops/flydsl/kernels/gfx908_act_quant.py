# SPDX-License-Identifier: Apache-2.0
"""Activation quantization for the HY4 G128 int8 path on gfx908 (FlyDSL).

One 256-thread block per row and 2048-column tile: each thread quantizes eight
consecutive elements; the sixteen threads of a 128-wide group reduce the
maximum and the code sum through the wavefront (ds_bpermute). The rule is the
Triton `_symmetric_codes` one: v = fp16 -> fp32, scale = max(max|v|/127, 1e-30),
codes = nearbyint(v / scale), sums = sum(codes), so codes, scales and sums are
bit-identical. k may be any multiple of 128 (the last tile is masked); the
sum is computed only when asked for (the fixed-zero symmetric checkpoints do
not need it).
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
import torch
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, scf
from flydsl.expr.typing import T

from .tensor_shim import _run_compiled

THREADS = 256
COLS = 8
TILE = THREADS * COLS


def _raw(value):
    return value.ir_value() if hasattr(value, "ir_value") else value


def _fmax(a, b):
    return fx.Float32(arith.maximumf(_raw(a), _raw(b)))


def _abs(a):
    return fx.Float32(fx.math.absf(_raw(a)))


def _nearbyint(x):
    return fx.Float32(fx.math.roundeven(_raw(x)))


def _bperm(value, lane):
    return fx.Float32(fx.Int32(fx.rocdl.ds_bpermute(T.i32, (lane * 4).ir_value(), value.bitcast(fx.Int32).ir_value())).bitcast(fx.Float32))


def _bperm_i(value, lane):
    return fx.Int32(fx.rocdl.ds_bpermute(T.i32, (lane * 4).ir_value(), value.ir_value()))


def reduce16(vals, is_sum, lane):
    out_v = list(vals)
    for o in (1, 2, 4, 8):
        out_v = [(v + _bperm(v, lane ^ o)) if is_sum else _fmax(v, _bperm(v, lane ^ o)) for v in out_v]
    return out_v


def _body(with_sums, x, q, s, sums, k):
    f16x8 = T.vec(8, T.f16)
    row = fx.Int32(fx.gpu.block_id("x"))
    tile = fx.Int32(fx.gpu.block_id("y"))
    tid = fx.Int32(fx.gpu.thread_id("x"))
    lane = tid & 63
    c = tile * TILE + tid * COLS
    k64 = k.to(fx.Int64)
    base = x + (fx.Int64(row) * k64 + c.to(fx.Int64))
    blk = scf.IfOp(_raw(c < k), results_=[f16x8], has_else=True)
    with ir.InsertionPoint(blk.then_block):
        scf.YieldOp([_raw(fx.Vector(llvm.load(f16x8, base.llvm_ptr, alignment=16)))])
    with ir.InsertionPoint(blk.else_block):
        scf.YieldOp([_raw(fx.Vector.from_elements([fx.Float16(0.0)] * 8))])
    v = fx.Vector(blk.results[0])
    v = [fx.Float32(v[i].to(fx.Float32)) for i in range(8)]
    a = [_abs(x) for x in v]
    m = _fmax(_fmax(_fmax(a[0], a[1]), _fmax(a[2], a[3])), _fmax(_fmax(a[4], a[5]), _fmax(a[6], a[7])))
    m = reduce16([m], False, lane)[0]
    scale = _fmax(m / fx.Float32(127.0), fx.Float32(1e-30))
    ci = [_nearbyint(v[i] / scale).to(fx.Int32) for i in range(8)]
    if with_sums:
        # integer sum through the fp32 permute path: exact for |sum| < 2**24
        f = [x.to(fx.Float32) for x in ci]
        total = reduce16([f[0] + f[1] + f[2] + f[3] + f[4] + f[5] + f[6] + f[7]], True, lane)[0]
        total_i = _nearbyint(total).to(fx.Int32)
    qbase = q + (fx.Int64(row) * k64 + c.to(fx.Int64))
    blk = scf.IfOp(_raw(c < k))
    with ir.InsertionPoint(blk.then_block):
        llvm.store(fx.Vector.from_elements([fx.Int8(ci[i]) for i in range(8)]).ir_value(), qbase.llvm_ptr, alignment=8)
        blk2 = scf.IfOp(_raw((tid & 15) == 0))
        with ir.InsertionPoint(blk2.then_block):
            gidx = (fx.Int64(row) * (k64 // 128) + (c >> 7).to(fx.Int64))
            (s + gidx).store(scale)
            if with_sums:
                (sums + gidx).store(total_i)
            scf.YieldOp([])
        scf.YieldOp([])


@cache
def _kernel(with_sums: bool = True):
    @flyc.kernel(
        name="aiter_act_quant_g128_gfx908",
        known_block_size=[THREADS, 1, 1],
    )
    def quant(x: fx.Pointer, q: fx.Pointer, s: fx.Pointer, sums: fx.Pointer, k: fx.Int32):
        _body(with_sums, x, q, s, sums, k)

    @flyc.jit
    def launch(x: fx.Pointer, q: fx.Pointer, s: fx.Pointer, sums: fx.Pointer, k: fx.Int32, rows: fx.Int32, tiles: fx.Int32, stream: fx.Stream):
        quant(x, q, s, sums, k).launch(grid=(rows, tiles, 1), block=(THREADS, 1, 1), stream=stream)

    return launch


def act_quant(x, with_sums=True):
    """x: [m, k] fp16 contiguous, k a multiple of 128 -> (int8 codes, fp32 scales [m, k/128], int32 sums).

    with_sums=False omits the sums (the fixed-zero symmetric weights do not
    read them) and returns (codes, scales).
    """
    m, k = x.shape
    if x.dtype != torch.float16 or k % 128 or k == 0:
        raise ValueError("act_quant needs fp16 [m, k] with k a positive multiple of 128")
    q = torch.empty((m, k), dtype=torch.int8, device=x.device)
    s = torch.empty((m, k // 128), dtype=torch.float32, device=x.device)
    sums = torch.empty((m, k // 128), dtype=torch.int32, device=x.device) if with_sums else torch.zeros((1,), dtype=torch.int32, device=x.device)
    ptrs = [flyc.from_c_void_p(fx.Float16, x.data_ptr(), assumed_align=16), flyc.from_c_void_p(fx.Int8, q.data_ptr(), assumed_align=16),
            flyc.from_c_void_p(fx.Float32, s.data_ptr(), assumed_align=4), flyc.from_c_void_p(fx.Int32, sums.data_ptr(), assumed_align=4)]
    _run_compiled(_kernel(with_sums), *ptrs, k, m, -(-k // TILE), fx.Stream(torch.cuda.current_stream(x.device)))
    return (q, s, sums) if with_sums else (q, s)
