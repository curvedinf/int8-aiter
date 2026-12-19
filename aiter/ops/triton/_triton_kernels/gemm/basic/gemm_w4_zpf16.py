# SPDX-License-Identifier: MIT
# Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
"""Packed low-bit weight x 16-bit activation GEMM with FP16 group metadata.

Derived from the upstream ``gemm_a16w4`` kernel. Differences that matter for
numerics:

* The zero point is an FP16 value, not a uint8 code, and it is used exactly as
  the checkpoint stores it (``ZERO_MODE`` below).
* The weight is rebuilt in FP32 and rounded once to the activation dtype
  before the dot. There is no scale-after-dot branch: a fractional zero point
  has no exact integer form.
* K is accumulated sequentially. There is no split-K.
* FP fusion is disabled at launch, so ``q * scale + min`` stays a multiply
  followed by an add.

Formats (``CODE_BITS``, ``ZERO_MODE``):

* 4, 0 -- ``fractional_q4``: uint4 codes two per byte (low nibble = even
  column), FP16 scale and FP16 fractional offset per group;
  ``w = bf16((q + offset) * scale)``.
* 4, 1 -- affine int4 (``Q4_1`` layout): FP16 scale and FP16 minimum;
  ``w = bf16(q * scale + min)``.
* 8, 2 -- symmetric int8 (``Q8_0`` layout): int8 codes, FP16 scale;
  ``w = bf16(q * scale)``.
"""

import triton
import triton.language as tl


@triton.jit
def _unpack_uint4(w, BLOCK_SIZE_N: tl.constexpr, BLOCK_SIZE_K: tl.constexpr):
    """Unpack int32 words [BLOCK_SIZE_N, BLOCK_SIZE_K // 8] to uint4 values
    [BLOCK_SIZE_N, BLOCK_SIZE_K].

    Nibble i of a word is element i of its 8 K values: the low nibble of each
    byte is the even column, which is the checkpoint's packing order.
    """
    x0 = w & 0xF
    x1 = (w >> 4) & 0xF
    x2 = (w >> 8) & 0xF
    x3 = (w >> 12) & 0xF
    x4 = (w >> 16) & 0xF
    x5 = (w >> 20) & 0xF
    x6 = (w >> 24) & 0xF
    x7 = (w >> 28) & 0xF
    x = tl.join(
        tl.join(tl.join(x0, x4), tl.join(x2, x6)),
        tl.join(tl.join(x1, x5), tl.join(x3, x7)),
    )
    return tl.reshape(x, (BLOCK_SIZE_N, BLOCK_SIZE_K))


@triton.jit
def _pid_grid(pid, num_pid_m, num_pid_n, GROUP_SIZE_M: tl.constexpr):
    """Map a 1D pid to 2D grid coordinates (pid_m, pid_n)."""
    if GROUP_SIZE_M == 1:
        pid_m = pid // num_pid_n
        pid_n = pid % num_pid_n
    else:
        num_pid_in_group = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        tl.assume(group_size_m >= 0)
        pid_m = first_pid_m + (pid % group_size_m)
        pid_n = (pid % num_pid_in_group) // group_size_m
    return pid_m, pid_n


@triton.jit
def _gemm_w4_zpf16_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    b_scales_ptr,
    b_zp_ptr,
    bias_ptr,
    M,
    N,
    K,
    K_OFFSET,
    stride_am,
    stride_ak,
    stride_bn,
    stride_bk,
    stride_cm,
    stride_cn,
    stride_bsn,
    stride_bsk,
    stride_bzn,
    stride_bzk,
    # Meta-parameters
    GROUP_K: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    CODE_BITS: tl.constexpr,
    ZERO_MODE: tl.constexpr,
    ADD_BIAS: tl.constexpr,
    num_warps: tl.constexpr,
    num_stages: tl.constexpr,
):
    """Compute C = A x dequant(B)^T (+ bias).

    A is [M, K], B is [N, K // 8] int32 words (CODE_BITS 4: 8 uint4 values of
    consecutive K per word) or [N, K] int8 (CODE_BITS 8). One scale, and one
    zero point unless ZERO_MODE is 2, per row and per GROUP_K values of K.
    K is a multiple of BLOCK_SIZE_K, and BLOCK_SIZE_K is either a divisor or a
    multiple of GROUP_K. The accumulator is FP32 and the output is the
    activation dtype.

    K_OFFSET is the column of the unsharded matrix this shard starts at: a
    tensor-parallel row slice can begin inside a group, so the group of a K
    tile is read from the unsharded column. The scale and zero point tensors
    hold the groups the shard touches.
    """
    tl.assume(stride_am > 0)
    tl.assume(stride_ak > 0)
    tl.assume(stride_bn > 0)
    tl.assume(stride_bk > 0)
    tl.assume(stride_cm > 0)
    tl.assume(stride_cn > 0)
    tl.assume(stride_bsn > 0)
    tl.assume(stride_bsk >= 0)
    tl.assume(stride_bzn > 0)
    tl.assume(stride_bzk >= 0)

    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(M, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    pid_m, pid_n = _pid_grid(pid, num_pid_m, num_pid_n, GROUP_SIZE_M=GROUP_SIZE_M)

    tl.assume(pid_m >= 0)
    tl.assume(pid_n >= 0)

    offs_k = tl.arange(0, BLOCK_SIZE_K)
    offs_am = (pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)) % M
    offs_bn = (pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)) % N

    # The weight tile is the first dot operand: acc[n, m] = sum_k W[n, k] * A[m, k].
    a_cols = a_ptr + offs_am[None, :] * stride_am
    if CODE_BITS == 4:
        offs_kw = tl.arange(0, BLOCK_SIZE_K // 8)
        b_ptrs = (
            b_ptr
            + offs_bn[:, None] * stride_bn
            + offs_kw[None, :] * stride_bk
        )
    else:
        b_ptrs = b_ptr + offs_bn[:, None] * stride_bn + offs_k[None, :] * stride_bk
    bs_rows = b_scales_ptr + offs_bn * stride_bsn
    bz_rows = b_zp_ptr + offs_bn * stride_bzn

    acc = tl.zeros((BLOCK_SIZE_N, BLOCK_SIZE_M), dtype=tl.float32)
    # One scale per row per K tile, or BLOCK_SIZE_K // GROUP_K of them.
    SCALE_PER_TILE: tl.constexpr = GROUP_K % BLOCK_SIZE_K == 0
    NUM_G: tl.constexpr = BLOCK_SIZE_K // GROUP_K
    for k in range(0, tl.cdiv(K, BLOCK_SIZE_K)):
        offs_ks = k * BLOCK_SIZE_K + offs_k
        a = tl.load(a_cols + offs_ks[:, None] * stride_ak)
        b = tl.load(b_ptrs)
        if CODE_BITS == 4:
            q = _unpack_uint4(b, BLOCK_SIZE_N, BLOCK_SIZE_K)
        else:
            q = b.to(tl.int32)
        if SCALE_PER_TILE:
            # The K tile lies in one group: one scale and zero point per row.
            # Group column 0 of the shard is unsharded group K_OFFSET // GROUP_K.
            g = (K_OFFSET + k * BLOCK_SIZE_K) // GROUP_K - K_OFFSET // GROUP_K
            scale = tl.load(bs_rows + g * stride_bsk).to(tl.float32)
            if ZERO_MODE == 0:
                zp = tl.load(bz_rows + g * stride_bzk).to(tl.float32)
                w = ((q.to(tl.float32) + zp[:, None]) * scale[:, None]).to(
                    a_ptr.dtype.element_ty
                )
            elif ZERO_MODE == 1:
                zp = tl.load(bz_rows + g * stride_bzk).to(tl.float32)
                w = (q.to(tl.float32) * scale[:, None] + zp[:, None]).to(
                    a_ptr.dtype.element_ty
                )
            else:
                w = (q.to(tl.float32) * scale[:, None]).to(a_ptr.dtype.element_ty)
        else:
            # The K tile spans NUM_G groups: load their scales and zero points
            # as one block and broadcast each over its group.
            offs_g = (
                (K_OFFSET + k * BLOCK_SIZE_K) // GROUP_K
                - K_OFFSET // GROUP_K
                + tl.arange(0, NUM_G)
            )
            scale = tl.load(bs_rows[:, None] + offs_g[None, :] * stride_bsk).to(
                tl.float32
            )
            if ZERO_MODE == 0:
                zp = tl.load(bz_rows[:, None] + offs_g[None, :] * stride_bzk).to(
                    tl.float32
                )
                w = (
                    (q.reshape(BLOCK_SIZE_N, NUM_G, GROUP_K).to(tl.float32)
                     + zp[:, :, None])
                    * scale[:, :, None]
                ).to(a_ptr.dtype.element_ty)
            elif ZERO_MODE == 1:
                zp = tl.load(bz_rows[:, None] + offs_g[None, :] * stride_bzk).to(
                    tl.float32
                )
                w = (
                    q.reshape(BLOCK_SIZE_N, NUM_G, GROUP_K).to(tl.float32)
                    * scale[:, :, None]
                    + zp[:, :, None]
                ).to(a_ptr.dtype.element_ty)
            else:
                w = (
                    q.reshape(BLOCK_SIZE_N, NUM_G, GROUP_K).to(tl.float32)
                    * scale[:, :, None]
                ).to(a_ptr.dtype.element_ty)
            w = tl.reshape(w, (BLOCK_SIZE_N, BLOCK_SIZE_K))
        acc = tl.dot(w, a, acc)
        if CODE_BITS == 4:
            b_ptrs += (BLOCK_SIZE_K // 8) * stride_bk
        else:
            b_ptrs += BLOCK_SIZE_K * stride_bk

    offs_cm = pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
    if ADD_BIAS:
        acc += tl.load(bias_ptr + offs_bn).to(tl.float32)[:, None]
    c = acc.to(c_ptr.type.element_ty)
    c_ptrs = (
        c_ptr
        + offs_cm[None, :] * stride_cm
        + offs_cn[:, None] * stride_cn
    )
    c_mask = (offs_cm[None, :] < M) & (offs_cn[:, None] < N)
    tl.store(c_ptrs, c, mask=c_mask)
