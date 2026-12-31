# SPDX-License-Identifier: Apache-2.0
"""Bitwise gfx908 GDN single-span decode recurrence for the Mistral5 layer.

The kernel is the FlyDSL counterpart of Loom's @llm.mistral5.gdp.recurrent_register
wavefront: one wave owns one value column and four consecutive keys, carries the
decay/update/read recurrence in registers, and publishes state only at the end
of the span. It is compiled for heads=6, kd=128, vd=64 and updates=3.
"""

from functools import cache

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import arith, llvm, rocdl, scf
from flydsl.expr import range_constexpr
from flydsl.expr.typing import T

from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

THREADS = 64
HEADS = 6
KD = 128
VD = 64
UPDATES = 3
KNAME = "aiter_gdp_recurrent_gfx908"
SCALE_BITS = 0x3DB504F3
EPS = 9.999999975e-07
NEG_LOG2E = -1.4426950408889634


def _raw(x):
    return x.ir_value() if hasattr(x, "ir_value") else x


def _asr(a, b):
    return fx.Int32(arith.shrsi(_raw(a), _raw(b)))


def _shuffle_xor_f32(value, lane, distance):
    word = value.bitcast(fx.Int32)
    other = fx.Int32(
        rocdl.ds_bpermute(
            T.i32,
            ((lane ^ fx.Int32(distance)) * fx.Int32(4)).ir_value(),
            word.ir_value(),
        )
    )
    return other.bitcast(fx.Float32)


def _v_exp2(x):
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [_raw(x)],
            "v_exp_f32 $0, $1",
            "=v,v",
        )
    )


def _v_rcp(x):
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [_raw(x)],
            "v_rcp_f32 $0, $1",
            "=v,v",
        )
    )


def _v_rsq(x):
    return fx.Float32(
        llvm.inline_asm(
            T.f32,
            [_raw(x)],
            "v_rsq_f32 $0, $1",
            "=v,v",
        )
    )


def _logistic(x):
    scaled = x * fx.Float32(NEG_LOG2E)
    exponent = _v_exp2(scaled)
    denominator = fx.Float32(1.0) + exponent
    return _v_rcp(denominator)


def _load_f32(ptr, byte_off):
    return fx.Float32(
        llvm.load(T.f32, (ptr + fx.Int64(byte_off)).llvm_ptr, alignment=4)
    )


def _store_f32(ptr, byte_off, value):
    llvm.store(_raw(value), (ptr + fx.Int64(byte_off)).llvm_ptr, alignment=4)


def _load_i32(ptr, byte_off):
    return fx.Int32(
        llvm.load(T.i32, (ptr + fx.Int64(byte_off)).llvm_ptr, alignment=4)
    )


def _load_i64(ptr, byte_off):
    return fx.Int64(
        llvm.load(T.i64, (ptr + fx.Int64(byte_off)).llvm_ptr, alignment=8)
    )


def _load_vec4(ptr, byte_off):
    v = fx.Vector(
        llvm.load(T.vec(4, T.f32), (ptr + fx.Int64(byte_off)).llvm_ptr, alignment=16)
    )
    return [fx.Float32(v[i]) for i in range_constexpr(4)]


def _store_vec4(ptr, byte_off, vals):
    vec = fx.Vector.from_elements([_raw(v) for v in vals])
    llvm.store(vec.ir_value(), (ptr + fx.Int64(byte_off)).llvm_ptr, alignment=16)


def _dot_and_norm(a, b, lane):
    products = [a[i] * b[i] for i in range_constexpr(4)]
    squares = [a[i] * a[i] for i in range_constexpr(4)]
    dot = fx.Float32(0.0)
    norm = fx.Float32(0.0)
    for i in range_constexpr(4):
        dot = dot + products[i]
        norm = norm + squares[i]
    for distance in (1, 2, 4, 8, 16, 32):
        dot = dot + _shuffle_xor_f32(dot, lane, distance)
        norm = norm + _shuffle_xor_f32(norm, lane, distance)
    return dot, norm


def _body(epoch, rows, query, key, value, decays, betas, state, output, layer):
    tid = fx.Int32(fx.gpu.thread_id("x"))
    head = fx.Int32(fx.gpu.block_id("x"))
    column = fx.Int32(fx.gpu.block_id("y"))
    span = fx.Int32(fx.gpu.block_id("z"))
    zero_i = fx.Int32(0)
    one_i = fx.Int32(1)
    span_count = _load_i32(epoch, 4)
    live_if = scf.IfOp(_raw(span < span_count))
    with ir.InsertionPoint(live_if.then_block):
        control = 12 + span * fx.Int32(20)
        count = _load_i32(epoch, control)
        position = _load_i32(epoch, control + fx.Int32(4))
        begin = _load_i32(epoch, control + fx.Int32(8))
        row = _load_i32(epoch, control + fx.Int32(12))
        end = begin + count
        entry = row * fx.Int32(32)
        anchor = _load_i64(rows, entry)
        writer = _load_i64(rows, entry + fx.Int32(8))
        frontier = _load_i64(rows, entry + fx.Int32(24))
        position64 = fx.Int64(position)
        at_fork = position64 == frontier
        reader = at_fork.select(anchor, writer)
        read_off = reader + layer
        write_off = writer + layer
        fresh = position == zero_i

        lane = tid & fx.Int32(63)
        first_key = lane * fx.Int32(4)
        in_width = first_key < fx.Int32(KD)
        nonempty = begin < end
        inside = in_width & nonempty
        state_base = (head * fx.Int32(VD) + column) * fx.Int32(KD) + first_key
        state_byte = fx.Int64(state_base) * fx.Int64(4)
        has_history = position != zero_i
        read_state = inside & has_history
        init_if = scf.IfOp(_raw(read_state), results_=[T.f32] * 4, has_else=True)
        with ir.InsertionPoint(init_if.then_block):
            vals = _load_vec4(state, read_off + state_byte)
            scf.YieldOp([_raw(v) for v in vals])
        with ir.InsertionPoint(init_if.else_block):
            scf.YieldOp([_raw(fx.Float32(0.0)) for _ in range_constexpr(4)])
        init = [fx.Float32(init_if.results[i]) for i in range_constexpr(4)]
        init_vals = [_raw(v) for v in init]
        loop = scf.ForOp(
            begin.ir_value(),
            end.ir_value(),
            one_i.ir_value(),
            init_vals,
        )
        with ir.InsertionPoint(loop.body):
            token = fx.Int32(loop.induction_variable)
            cur = [fx.Float32(loop.inner_iter_args[i]) for i in range_constexpr(4)]
            retain = _load_f32(decays, (token * fx.Int32(HEADS) + head) * fx.Int32(4))
            key_list = []
            expected_list = []
            logit_list = []
            for update in range_constexpr(UPDATES):
                key_index = (
                    ((token * fx.Int32(UPDATES) + fx.Int32(update)) * fx.Int32(HEADS) + head)
                    * fx.Int32(KD)
                    + first_key
                )
                safe_index = inside.select(key_index, zero_i)
                key_vals = _load_vec4(key, fx.Int64(safe_index) * fx.Int64(4))
                key_vals = [
                    inside.select(key_vals[i], fx.Float32(0.0)) for i in range_constexpr(4)
                ]
                key_list.append(key_vals)
                v_index = (
                    ((token * fx.Int32(UPDATES) + fx.Int32(update)) * fx.Int32(HEADS) + head)
                    * fx.Int32(VD)
                    + column
                )
                expected_list.append(_load_f32(value, fx.Int64(v_index) * fx.Int64(4)))
                beta_index = (
                    (token * fx.Int32(UPDATES) + fx.Int32(update)) * fx.Int32(HEADS) + head
                )
                logit_list.append(_load_f32(betas, fx.Int64(beta_index) * fx.Int64(4)))
            q_index = (token * fx.Int32(HEADS) + head) * fx.Int32(KD) + first_key
            q_safe = inside.select(q_index, zero_i)
            q_vals = _load_vec4(query, fx.Int64(q_safe) * fx.Int64(4))
            q_vals = [
                inside.select(q_vals[i], fx.Float32(0.0)) for i in range_constexpr(4)
            ]
            cur = [cur[i] * retain for i in range_constexpr(4)]
            for update in range_constexpr(UPDATES):
                key_vals = key_list[update]
                dot, norm = _dot_and_norm(key_vals, cur, lane)
                inverse = _v_rsq(norm + fx.Float32(EPS))
                projected = dot * inverse
                error = expected_list[update] - projected
                strength = _logistic(logit_list[update])
                delta = strength * error
                scaled = delta * inverse
                cur = [cur[i] + scaled * key_vals[i] for i in range_constexpr(4)]
            qdot, qnorm = _dot_and_norm(q_vals, cur, lane)
            qinv = _v_rsq(qnorm + fx.Float32(EPS))
            normalized = qdot * qinv
            leader = lane == zero_i
            out_index = (token * fx.Int32(HEADS) + head) * fx.Int32(VD) + column
            result = normalized * fx.Float32(0.08838834764831845)
            store_if = scf.IfOp(_raw(leader))
            with ir.InsertionPoint(store_if.then_block):
                _store_f32(output, fx.Int64(out_index) * fx.Int64(4), result)
                scf.YieldOp([])
            scf.YieldOp([_raw(v) for v in cur])
        final = [fx.Float32(loop.results[i]) for i in range_constexpr(4)]
        store_state = scf.IfOp(_raw(inside))
        with ir.InsertionPoint(store_state.then_block):
            _store_vec4(state, write_off + state_byte, final)
            scf.YieldOp([])
        scf.YieldOp([])


@cache
def recurrent_kernel():
    @flyc.kernel(name=KNAME, known_block_size=[THREADS, 1, 1])
    def kernel(
        epoch: fx.Pointer,
        rows: fx.Pointer,
        query: fx.Pointer,
        key: fx.Pointer,
        value: fx.Pointer,
        decays: fx.Pointer,
        betas: fx.Pointer,
        state: fx.Pointer,
        output: fx.Pointer,
        layer: fx.Int64,
    ):
        _body(epoch, rows, query, key, value, decays, betas, state, output, layer)

    @flyc.jit
    def launch(
        epoch: fx.Pointer,
        rows: fx.Pointer,
        query: fx.Pointer,
        key: fx.Pointer,
        value: fx.Pointer,
        decays: fx.Pointer,
        betas: fx.Pointer,
        state: fx.Pointer,
        output: fx.Pointer,
        layer: fx.Int64,
        spans: fx.Int32,
        stream: fx.Stream,
    ):
        kernel(epoch, rows, query, key, value, decays, betas, state, output, layer).launch(
            grid=(HEADS, VD, spans),
            block=(THREADS, 1, 1),
            stream=stream,
        )

    return launch


def launch_recurrent(
    epoch,
    rows,
    query,
    key,
    value,
    decays,
    betas,
    state,
    output,
    *,
    layer=0,
    spans=1,
    stream=None,
):
    import torch

    if stream is None:
        stream = fx.Stream(torch.cuda.current_stream(state.device))
    ptrs = [
        flyc.from_c_void_p(fx.Uint8, epoch.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Uint8, rows.data_ptr(), assumed_align=8),
        flyc.from_c_void_p(fx.Uint8, query.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Uint8, key.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Uint8, value.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Uint8, decays.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Uint8, betas.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Uint8, state.data_ptr(), assumed_align=4),
        flyc.from_c_void_p(fx.Uint8, output.data_ptr(), assumed_align=4),
    ]
    _run_compiled(recurrent_kernel(), *ptrs, layer, spans, stream)
